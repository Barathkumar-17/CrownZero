"""Stage 0 Behavioral Cloning trainer from blank random weights.

CLI compatible with ml/colab/ablation_worker.ipynb:
    python ml/train_bc_league.py --config <yaml> --data <dir_or_npz> --out <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.league_model import (
    FRAME_STACK,
    NUM_CARD_CHOICES,
    SINGLE_FRAME_CHANNELS,
    TACTICAL_COLS,
    apply_legal_masks,
    build_model,
    infer_legal_card_mask,
    infer_legal_tile_mask,
    is_card_spell,
)


def atomic_save_state_dict(model: torch.nn.Module, dst: Path) -> None:
    """Atomically save a pure model state_dict (.pt) via temp file rename."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, dst)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return dict(data) if isinstance(data, dict) else {}


def load_class_weight_tensor(
    data_path: Path,
    override_path: str | Path | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor | None:
    """Load optional 5-class card loss weights from class_weights.json."""
    candidates: list[Path] = []
    if override_path is not None:
        candidates.append(Path(override_path))
    if data_path.is_dir():
        candidates.append(data_path / "class_weights.json")
        candidates.append(data_path.parent / "class_weights.json")
    else:
        candidates.append(data_path.parent / "class_weights.json")

    found = next((p for p in candidates if p.is_file()), None)
    if found is None:
        return None

    raw = json.loads(found.read_text(encoding="utf-8"))
    vec: list[float] | None = None
    if isinstance(raw, list) and len(raw) == NUM_CARD_CHOICES:
        vec = [float(x) for x in raw]
    elif isinstance(raw, dict):
        for key in ("card_class_weights", "class_weights", "card_weights"):
            val = raw.get(key)
            if isinstance(val, list) and len(val) == NUM_CARD_CHOICES:
                vec = [float(x) for x in val]
                break
        if vec is None and all(str(i) in raw for i in range(NUM_CARD_CHOICES)):
            vec = [float(raw[str(i)]) for i in range(NUM_CARD_CHOICES)]
        elif vec is None and "wait" in raw and "play" in raw:
            w0 = float(raw["wait"])
            wp = float(raw["play"])
            vec = [w0, wp, wp, wp, wp]
    if vec is None:
        return None
    return torch.tensor(vec, dtype=torch.float32, device=device)


def _pick_first_key(npz: Any, keys: tuple[str, ...]) -> np.ndarray | None:
    for key in keys:
        if key in npz.files:
            return np.asarray(npz[key])
    return None


def _stack_frames(spatial: np.ndarray, episode_ids: np.ndarray, frame_stack: int) -> np.ndarray:
    """Build [N, 14*K, 16, 12] stacks respecting episode boundaries."""
    if frame_stack <= 1 or spatial.shape[1] == SINGLE_FRAME_CHANNELS * frame_stack:
        return spatial.astype(np.float32, copy=False)
    n, c, h, w = spatial.shape
    if c != SINGLE_FRAME_CHANNELS:
        return spatial.astype(np.float32, copy=False)
    out = np.empty((n, c * frame_stack, h, w), dtype=np.float32)
    for i in range(n):
        ep = episode_ids[i]
        frames = []
        for offset in range(frame_stack - 1, -1, -1):
            j = i - offset
            while j < i and (j < 0 or episode_ids[j] != ep):
                j += 1
            frames.append(spatial[max(0, j)])
        out[i] = np.concatenate(frames, axis=0)
    return out


class TrajectoryBCDataset(Dataset):
    """In-memory behavioral cloning dataset loaded from one or more .npz files."""

    def __init__(self, data_path: str | Path, frame_stack: int = FRAME_STACK) -> None:
        root = Path(data_path)
        if root.is_file():
            npz_files = [root]
        elif root.is_dir():
            npz_files = sorted(p for p in root.rglob("*.npz") if p.is_file())
        else:
            raise FileNotFoundError(f"Dataset path not found: {root}")
        if not npz_files:
            raise FileNotFoundError(f"No .npz files found under {root}")

        spatial_parts: list[np.ndarray] = []
        global_parts: list[np.ndarray] = []
        card_parts: list[np.ndarray] = []
        zone_parts: list[np.ndarray] = []
        card_mask_parts: list[np.ndarray] = []
        tile_mask_parts: list[np.ndarray] = []
        win_parts: list[np.ndarray] = []
        win_valid_parts: list[np.ndarray] = []
        elixir_parts: list[np.ndarray] = []
        elixir_valid_parts: list[np.ndarray] = []
        episode_parts: list[np.ndarray] = []

        ep_counter = 0
        for path in npz_files:
            with np.load(path, allow_pickle=False) as npz:
                sp = _pick_first_key(npz, ("spatial_grid", "spatial", "states_spatial"))
                gv = _pick_first_key(npz, ("global_vector", "glob", "states_global"))
                card = _pick_first_key(npz, ("action_card_slot", "card_slot", "card_actions", "action_card"))
                if sp is None or gv is None or card is None:
                    continue

                n = int(sp.shape[0])
                if n == 0:
                    continue

                raw_ep = _pick_first_key(npz, ("episode_id", "episode_ids", "match_id"))
                if raw_ep is not None and len(raw_ep) == n:
                    ep_ids = raw_ep.astype(np.int64) + ep_counter
                    ep_counter = int(ep_ids.max()) + 1
                else:
                    ep_ids = np.full((n,), ep_counter, dtype=np.int64)
                    ep_counter += 1

                sp_stacked = _stack_frames(sp.astype(np.float32, copy=False), ep_ids, frame_stack)
                gv_f = gv.astype(np.float32, copy=False)
                card_i = card.astype(np.int64, copy=False).reshape(n)

                zone_idx = _pick_first_key(npz, ("action_zone_idx", "action_zone", "zone_idx", "zone_actions"))
                zone_xy = _pick_first_key(npz, ("action_zone_xy", "zone_xy"))
                if zone_idx is not None and zone_idx.ndim == 1:
                    z_i = zone_idx.astype(np.int64, copy=False).reshape(n)
                elif zone_xy is not None and zone_xy.ndim == 2 and zone_xy.shape[1] == 2:
                    z_i = (zone_xy[:, 0].astype(np.int64) * TACTICAL_COLS + zone_xy[:, 1].astype(np.int64)).reshape(n)
                elif zone_idx is not None and zone_idx.ndim == 2 and zone_idx.shape[1] == 2:
                    z_i = (zone_idx[:, 0].astype(np.int64) * TACTICAL_COLS + zone_idx[:, 1].astype(np.int64)).reshape(n)
                else:
                    z_i = np.zeros((n,), dtype=np.int64)
                z_i = np.clip(z_i, 0, 95)

                cm = _pick_first_key(npz, ("legal_card_mask", "card_mask"))
                if cm is None:
                    cm_arr = infer_legal_card_mask(torch.from_numpy(gv_f)).numpy().astype(np.uint8)
                else:
                    cm_arr = cm.astype(np.uint8, copy=False)

                tm = _pick_first_key(npz, ("legal_tile_mask", "tile_mask"))
                if tm is None:
                    tm_arr = infer_legal_tile_mask(torch.from_numpy(sp_stacked)).numpy().astype(np.uint8)
                else:
                    tm_arr = tm.astype(np.uint8, copy=False)

                win = _pick_first_key(npz, ("win_target", "outcome", "won"))
                if win is not None and len(win) == n:
                    win_arr = win.astype(np.float32, copy=False).reshape(n)
                    win_ok = np.ones((n,), dtype=np.float32)
                else:
                    win_arr = np.zeros((n,), dtype=np.float32)
                    win_ok = np.zeros((n,), dtype=np.float32)

                ex = _pick_first_key(npz, ("enemy_elixir_target", "enemy_elixir"))
                if ex is not None and len(ex) == n:
                    ex_arr = np.clip(ex.astype(np.float32, copy=False).reshape(n), 0.0, 10.0)
                    ex_ok = np.ones((n,), dtype=np.float32)
                else:
                    ex_arr = np.zeros((n,), dtype=np.float32)
                    ex_ok = np.zeros((n,), dtype=np.float32)

                spatial_parts.append(sp_stacked)
                global_parts.append(gv_f)
                card_parts.append(card_i)
                zone_parts.append(z_i)
                card_mask_parts.append(cm_arr)
                tile_mask_parts.append(tm_arr)
                win_parts.append(win_arr)
                win_valid_parts.append(win_ok)
                elixir_parts.append(ex_arr)
                elixir_valid_parts.append(ex_ok)
                episode_parts.append(ep_ids)

        if not spatial_parts:
            raise ValueError(f"No valid BC trajectories found in {root}")

        self.spatial = np.concatenate(spatial_parts, axis=0)
        self.global_vec = np.concatenate(global_parts, axis=0)
        self.card_target = np.concatenate(card_parts, axis=0)
        self.zone_target = np.concatenate(zone_parts, axis=0)
        self.legal_card_mask = np.concatenate(card_mask_parts, axis=0)
        self.legal_tile_mask = np.concatenate(tile_mask_parts, axis=0)
        self.win_target = np.concatenate(win_parts, axis=0)
        self.win_valid = np.concatenate(win_valid_parts, axis=0)
        self.elixir_target = np.concatenate(elixir_parts, axis=0)
        self.elixir_valid = np.concatenate(elixir_valid_parts, axis=0)
        # Match id of every frame, unique across files: the unit train/val is split by.
        self.episode_id = np.concatenate(episode_parts, axis=0)

    def __len__(self) -> int:
        return int(self.spatial.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "spatial": torch.from_numpy(self.spatial[idx]),
            "global_vec": torch.from_numpy(self.global_vec[idx]),
            "card_target": torch.tensor(self.card_target[idx], dtype=torch.long),
            "zone_target": torch.tensor(self.zone_target[idx], dtype=torch.long),
            "legal_card_mask": torch.from_numpy(self.legal_card_mask[idx].astype(np.bool_)),
            "legal_tile_mask": torch.from_numpy(self.legal_tile_mask[idx].astype(np.bool_)),
            "win_target": torch.tensor(self.win_target[idx], dtype=torch.float32),
            "win_valid": torch.tensor(self.win_valid[idx], dtype=torch.float32),
            "elixir_target": torch.tensor(self.elixir_target[idx], dtype=torch.float32),
            "elixir_valid": torch.tensor(self.elixir_valid[idx], dtype=torch.float32),
        }


def _batch_spell_mask(global_vec: torch.Tensor, card_target: torch.Tensor) -> torch.Tensor:
    """Compute [B] bool mask indicating whether each target card slot is a spell."""
    bsz = global_vec.shape[0]
    flags = [False] * bsz
    hand_ids = torch.round(global_vec[:, 4:8]).to(torch.long).cpu().tolist()
    slots = card_target.cpu().tolist()
    for i in range(bsz):
        s = int(slots[i])
        if 1 <= s <= 4:
            cid = int(hand_ids[i][s - 1])
            if cid >= 0:
                flags[i] = is_card_spell(cid)
    return torch.tensor(flags, dtype=torch.bool, device=global_vec.device)


def compute_bc_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    card_class_weight: torch.Tensor | None = None,
    zone_loss_coef: float = 1.0,
    aux_win_coef: float = 0.25,
    aux_elixir_coef: float = 0.05,
    use_legal_masks: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked Behavioral Cloning loss and accuracy metrics."""
    spatial = batch["spatial"]
    global_vec = batch["global_vec"]
    card_target = batch["card_target"]
    zone_target = batch["zone_target"]
    card_mask = batch["legal_card_mask"]
    tile_mask = batch["legal_tile_mask"]

    out = model(spatial, global_vec, card_choice=card_target)
    card_logits = out["card_logits"]
    zone_logits = out["zone_logits"]

    if use_legal_masks:
        # Ensure ground-truth slot is not masked out due to noisy dataset labels.
        safe_card_mask = card_mask.clone()
        safe_card_mask[torch.arange(card_target.shape[0], device=card_target.device), card_target] = True
        spell_mask = _batch_spell_mask(global_vec, card_target)
        card_logits, zone_logits = apply_legal_masks(
            card_logits,
            zone_logits,
            legal_card_mask=safe_card_mask,
            legal_tile_mask=tile_mask,
            is_spell_mask=spell_mask,
        )

    card_loss = F.cross_entropy(card_logits, card_target, weight=card_class_weight)

    play_mask = card_target > 0
    if bool(play_mask.any()):
        zone_loss = F.cross_entropy(zone_logits[play_mask], zone_target[play_mask])
        zone_acc = float((zone_logits[play_mask].argmax(dim=-1) == zone_target[play_mask]).float().mean().item())
    else:
        zone_loss = card_logits.new_tensor(0.0)
        zone_acc = 0.0

    total_loss = card_loss + zone_loss_coef * zone_loss

    win_valid = batch["win_valid"]
    if bool((win_valid > 0.5).any()) and aux_win_coef > 0.0:
        win_pred = out["win_logit"].squeeze(-1)
        win_mask = win_valid > 0.5
        win_loss = F.binary_cross_entropy_with_logits(win_pred[win_mask], batch["win_target"][win_mask])
        total_loss = total_loss + aux_win_coef * win_loss

    elixir_valid = batch["elixir_valid"]
    if bool((elixir_valid > 0.5).any()) and aux_elixir_coef > 0.0:
        ex_pred = out["enemy_elixir"].squeeze(-1)
        ex_mask = elixir_valid > 0.5
        ex_loss = F.mse_loss(ex_pred[ex_mask], batch["elixir_target"][ex_mask])
        total_loss = total_loss + aux_elixir_coef * ex_loss

    card_acc = float((card_logits.argmax(dim=-1) == card_target).float().mean().item())
    stats = {
        "loss": float(total_loss.detach().item()),
        "card_loss": float(card_loss.detach().item()),
        "zone_loss": float(zone_loss.detach().item()),
        "card_acc": card_acc,
        "zone_acc": zone_acc,
    }
    return total_loss, stats


def split_by_match(episode_id: np.ndarray, val_split: float, seed: int) -> tuple[list[int], list[int]]:
    """Train/val frame indices with whole matches on one side only.

    Frames of one match are near-duplicates (2 Hz, stacked frames overlap), so a frame-level
    split leaks training data into validation and makes val loss look better than it is.
    Holds out round(n_matches * val_split) matches (at least 1) when there are 2 or more
    matches; with a single match there is no honest held-out set, so val is empty.
    """
    matches = sorted(set(int(e) for e in episode_id.tolist()))
    if val_split <= 0 or len(matches) < 2:
        return list(range(len(episode_id))), []
    random.Random(seed).shuffle(matches)
    n_val = min(len(matches) - 1, max(1, round(len(matches) * val_split)))
    val_matches = set(matches[:n_val])
    in_val = np.isin(episode_id, list(val_matches))
    return np.flatnonzero(~in_val).tolist(), np.flatnonzero(in_val).tolist()


def train_bc(
    config: dict[str, Any],
    data_path: str | Path,
    out_dir: str | Path,
    class_weights_path: str | Path | None = None,
    device_name: str | None = None,
    use_wandb: bool = True,
) -> dict[str, Any]:
    """Run blank-weight Behavioral Cloning training and return summary metrics."""
    seed = int(config.get("seed", 42))
    set_seed(seed)

    device = torch.device(
        device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    variant = str(config.get("variant", "final"))
    frame_stack = int(config.get("frame_stack", FRAME_STACK))
    epochs = int(config.get("epochs", 15))
    batch_size = int(config.get("batch_size", 64))
    lr = float(config.get("lr", 1e-3))
    weight_decay = float(config.get("weight_decay", 1e-4))
    val_split = float(config.get("val_split", 0.1))
    grad_clip = float(config.get("max_grad_norm", 1.0))
    zone_loss_coef = float(config.get("zone_loss_coef", 1.0))
    aux_win_coef = float(config.get("aux_win_coef", 0.25))
    aux_elixir_coef = float(config.get("aux_elixir_coef", 0.05))
    use_legal_masks = bool(config.get("use_legal_masks", True))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dataset = TrajectoryBCDataset(data_path, frame_stack=frame_stack)
    train_idx, val_idx = split_by_match(dataset.episode_id, val_split, seed)
    n_matches = len(set(dataset.episode_id.tolist()))
    n_val_matches = len(set(dataset.episode_id[val_idx].tolist())) if val_idx else 0
    if val_split > 0 and not val_idx:
        print(f"[bc] only {n_matches} match(es): no held-out match, so no validation set (val loss = train loss)")
    print(f"[bc] split by match: {n_matches - n_val_matches} train / {n_val_matches} val matches, "
          f"{len(train_idx)} / {len(val_idx)} frames")

    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=min(batch_size, len(train_idx)), shuffle=True)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=min(batch_size, max(1, len(val_idx))), shuffle=False) if val_idx else None

    model = build_model(variant=variant).to(device)
    class_weight = load_class_weight_tensor(Path(data_path), override_path=class_weights_path, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    wb_run = None
    if use_wandb and any(k.startswith("WANDB_") for k in os.environ):  # wandb reads its own login from these
        try:
            import wandb  # type: ignore

            wb_run = wandb.init(
                project=os.environ.get("WANDB_PROJECT", str(config.get("wandb_project", "clash-ai-bc"))),
                name=os.environ.get("WANDB_NAME", str(config.get("run_name", f"bc_{variant}"))),
                config=config,
                reinit=True,
            )
        except Exception:
            wb_run = None

    csv_path = out_path / "bc_metrics.csv"
    best_val = float("inf")
    history: list[dict[str, Any]] = []

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["epoch", "train_loss", "val_loss", "card_acc", "zone_acc", "lr"],
        )
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            model.train()
            tr_losses, tr_cacc, tr_zacc = [], [], []
            for batch in train_loader:
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                loss, stats = compute_bc_loss(
                    model,
                    batch_dev,
                    card_class_weight=class_weight,
                    zone_loss_coef=zone_loss_coef,
                    aux_win_coef=aux_win_coef,
                    aux_elixir_coef=aux_elixir_coef,
                    use_legal_masks=use_legal_masks,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                tr_losses.append(stats["loss"])
                tr_cacc.append(stats["card_acc"])
                tr_zacc.append(stats["zone_acc"])

            train_loss = float(np.mean(tr_losses)) if tr_losses else 0.0
            card_acc = float(np.mean(tr_cacc)) if tr_cacc else 0.0
            zone_acc = float(np.mean(tr_zacc)) if tr_zacc else 0.0

            val_loss = train_loss
            if val_loader is not None:
                model.eval()
                val_losses, val_cacc, val_zacc = [], [], []
                with torch.inference_mode():
                    for batch in val_loader:
                        batch_dev = {k: v.to(device) for k, v in batch.items()}
                        _vloss, vstats = compute_bc_loss(
                            model,
                            batch_dev,
                            card_class_weight=class_weight,
                            zone_loss_coef=zone_loss_coef,
                            aux_win_coef=aux_win_coef,
                            aux_elixir_coef=aux_elixir_coef,
                            use_legal_masks=use_legal_masks,
                        )
                        val_losses.append(vstats["loss"])
                        val_cacc.append(vstats["card_acc"])
                        val_zacc.append(vstats["zone_acc"])
                if val_losses:
                    val_loss = float(np.mean(val_losses))
                    card_acc = float(np.mean(val_cacc))
                    zone_acc = float(np.mean(val_zacc))

            cur_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "card_acc": f"{card_acc:.4f}",
                "zone_acc": f"{zone_acc:.4f}",
                "lr": f"{cur_lr:.6g}",
            }
            writer.writerow(row)
            handle.flush()
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "card_acc": card_acc,
                    "zone_acc": zone_acc,
                }
            )

            atomic_save_state_dict(model, out_path / "latest_bc.pt")
            if val_loss <= best_val:
                best_val = val_loss
                atomic_save_state_dict(model, out_path / "best_bc.pt")

            if wb_run is not None:
                wb_run.log(
                    {
                        "epoch": epoch,
                        "bc/train_loss": train_loss,
                        "bc/val_loss": val_loss,
                        "bc/card_acc": card_acc,
                        "bc/zone_acc": zone_acc,
                        "bc/lr": cur_lr,
                    }
                )

    if wb_run is not None:
        wb_run.finish()

    return {
        "best_ckpt": str(out_path / "best_bc.pt"),
        "latest_ckpt": str(out_path / "latest_bc.pt"),
        "metrics_csv": str(csv_path),
        "start_loss": history[0]["train_loss"] if history else 0.0,
        "end_loss": history[-1]["train_loss"] if history else 0.0,
        "best_val_loss": best_val,
        "epochs": epochs,
        "train_matches": n_matches - n_val_matches,
        "val_matches": n_val_matches,
        "train_frames": len(train_idx),
        "val_frames": len(val_idx),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 0 Behavioral Cloning trainer (blank weights).")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--data", required=True, help="Path to .npz file or directory of .npz trajectories.")
    parser.add_argument("--out", required=True, help="Output directory for checkpoints and metrics CSV.")
    parser.add_argument("--class-weights", default=None, help="Optional explicit path to class_weights.json.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs from config.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size from config.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate from config.")
    parser.add_argument("--device", default=None, help="Device override (cpu or cuda).")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_yaml_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.seed is not None:
        cfg["seed"] = args.seed

    summary = train_bc(
        config=cfg,
        data_path=args.data,
        out_dir=args.out,
        class_weights_path=args.class_weights,
        device_name=args.device,
        use_wandb=not args.no_wandb,
    )
    print(
        f"[bc] done epochs={summary['epochs']} start_loss={summary['start_loss']:.4f} "
        f"end_loss={summary['end_loss']:.4f} best_ckpt={summary['best_ckpt']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
