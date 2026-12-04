"""Slice 4 sim-to-real calibration on live USB phone states.npz captures.

Loads a trained from-scratch .pt checkpoint and real observations recorded by
vision/state_extractor.py (states.npz), runs a short distillation / BC /
temporal-consistency calibration pass, and writes an atomic calibrated .pt.

Usage:
    python ml/finetune_live.py --checkpoint best.pt --data data/live_capture/ --out calibrated.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.league_model import (
    FRAME_STACK,
    SINGLE_FRAME_CHANNELS,
    TACTICAL_COLS,
    apply_legal_masks,
    build_model,
    infer_legal_card_mask,
    infer_legal_tile_mask,
    is_card_spell,
)


def atomic_save_state_dict(model: torch.nn.Module, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, dst)


def load_state_dict_file(path: str | Path) -> dict[str, torch.Tensor]:
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(blob, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in blob and isinstance(blob[key], dict):
                return blob[key]
        return blob
    raise ValueError(f"Unsupported checkpoint format in {ckpt_path}")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _segment_episodes(global_vec: np.ndarray, timestamps: np.ndarray | None) -> np.ndarray:
    """Assign episode IDs by splitting on timestamp gaps > 5s or match clock resets."""
    n = int(global_vec.shape[0])
    ep_ids = np.zeros((n,), dtype=np.int64)
    cur = 0
    for i in range(1, n):
        clock_reset = float(global_vec[i, 1]) + 0.02 < float(global_vec[i - 1, 1])
        time_gap = False
        if timestamps is not None and len(timestamps) == n:
            time_gap = abs(float(timestamps[i]) - float(timestamps[i - 1])) > 5000.0
        if clock_reset or time_gap:
            cur += 1
        ep_ids[i] = cur
    return ep_ids


def _build_stacks(spatial: np.ndarray, ep_ids: np.ndarray, frame_stack: int) -> np.ndarray:
    if frame_stack <= 1 or spatial.shape[1] == SINGLE_FRAME_CHANNELS * frame_stack:
        return spatial.astype(np.float32, copy=False)
    n, c, h, w = spatial.shape
    out = np.empty((n, c * frame_stack, h, w), dtype=np.float32)
    for i in range(n):
        ep = ep_ids[i]
        frames = []
        for offset in range(frame_stack - 1, -1, -1):
            j = i - offset
            while j < i and (j < 0 or ep_ids[j] != ep):
                j += 1
            frames.append(spatial[max(0, j)])
        out[i] = np.concatenate(frames, axis=0)
    return out


def load_live_states(data_path: str | Path, frame_stack: int = FRAME_STACK) -> dict[str, np.ndarray]:
    """Load one or more vision/state_extractor.py states.npz files."""
    root = Path(data_path)
    if root.is_file():
        files = [root]
    elif root.is_dir():
        files = sorted(p for p in root.rglob("*.npz") if p.is_file())
    else:
        raise FileNotFoundError(f"Live data path not found: {root}")
    if not files:
        raise FileNotFoundError(f"No .npz state files found under {root}")

    sp_list, gv_list, cm_list, tm_list, ep_list = [], [], [], [], []
    card_list, zone_list = [], []
    has_actions = True
    ep_offset = 0

    for path in files:
        with np.load(path, allow_pickle=False) as npz:
            if "spatial_grid" not in npz.files or "global_vector" not in npz.files:
                continue
            sp = np.asarray(npz["spatial_grid"], dtype=np.float32)
            gv = np.asarray(npz["global_vector"], dtype=np.float32)
            n = int(sp.shape[0])
            if n == 0:
                continue

            ts = np.asarray(npz["timestamps"]) if "timestamps" in npz.files else None
            local_eps = _segment_episodes(gv, ts) + ep_offset
            ep_offset = int(local_eps.max()) + 1
            stacked = _build_stacks(sp, local_eps, frame_stack)

            if "legal_card_mask" in npz.files:
                cm = np.asarray(npz["legal_card_mask"], dtype=np.uint8)
            else:
                cm = infer_legal_card_mask(torch.from_numpy(gv)).numpy().astype(np.uint8)

            if "legal_tile_mask" in npz.files:
                tm = np.asarray(npz["legal_tile_mask"], dtype=np.uint8)
            else:
                tm = infer_legal_tile_mask(torch.from_numpy(stacked)).numpy().astype(np.uint8)

            sp_list.append(stacked)
            gv_list.append(gv)
            cm_list.append(cm)
            tm_list.append(tm)
            ep_list.append(local_eps)

            if "action_card_slot" in npz.files:
                c_act = np.asarray(npz["action_card_slot"], dtype=np.int64).reshape(n)
                if "action_zone_idx" in npz.files:
                    z_act = np.asarray(npz["action_zone_idx"], dtype=np.int64).reshape(n)
                elif "action_zone_xy" in npz.files:
                    xy = np.asarray(npz["action_zone_xy"], dtype=np.int64)
                    z_act = (xy[:, 0] * TACTICAL_COLS + xy[:, 1]).reshape(n)
                else:
                    z_act = np.zeros((n,), dtype=np.int64)
                card_list.append(c_act)
                zone_list.append(np.clip(z_act, 0, 95))
            else:
                has_actions = False

    if not sp_list:
        raise ValueError(f"No valid states.npz observations found in {root}")

    pack: dict[str, np.ndarray] = {
        "spatial": np.concatenate(sp_list, axis=0),
        "global_vec": np.concatenate(gv_list, axis=0),
        "legal_card_mask": np.concatenate(cm_list, axis=0),
        "legal_tile_mask": np.concatenate(tm_list, axis=0),
        "episode_id": np.concatenate(ep_list, axis=0),
    }
    if has_actions and card_list:
        pack["action_card_slot"] = np.concatenate(card_list, axis=0)
        pack["action_zone_idx"] = np.concatenate(zone_list, axis=0)
    return pack


def _perturb_live_obs(
    spatial: torch.Tensor,
    global_vec: torch.Tensor,
    unit_drop_prob: float = 0.12,
    elixir_noise_std: float = 0.03,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply mild realistic phone-vision dropout and elixir reading jitter."""
    sp_noisy = spatial.clone()
    bsz, channels, h, w = sp_noisy.shape
    num_frames = channels // SINGLE_FRAME_CHANNELS
    for f in range(num_frames):
        base = f * SINGLE_FRAME_CHANNELS
        keep = (torch.rand((bsz, 1, h, w), device=spatial.device) > unit_drop_prob).to(sp_noisy.dtype)
        sp_noisy[:, base : base + 12] = sp_noisy[:, base : base + 12] * keep

    gv_noisy = global_vec.clone()
    noise = torch.randn_like(gv_noisy[:, 0]) * elixir_noise_std
    gv_noisy[:, 0] = (gv_noisy[:, 0] + noise).clamp(0.0, 1.0)
    return sp_noisy, gv_noisy


def _derive_hp_win_anchor(global_vec: torch.Tensor) -> torch.Tensor:
    """Soft calibration anchor from remaining ally vs enemy tower HP fractions."""
    ally_hp = global_vec[:, 13:16].sum(dim=1)
    enemy_hp = global_vec[:, 16:19].sum(dim=1)
    diff = ally_hp - enemy_hp
    return torch.sigmoid(2.0 * diff)


def finetune_live(
    checkpoint_path: str | Path,
    data_path: str | Path,
    out_path: str | Path,
    variant: str = "final",
    frame_stack: int = FRAME_STACK,
    epochs: int = 8,
    batch_size: int = 32,
    lr: float = 1e-4,
    anchor_kl: float = 0.5,
    temp_consistency_coef: float = 0.2,
    device_name: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run sim-to-real calibration on live phone states.npz and save calibrated .pt."""
    _set_seed(seed)
    device = torch.device(
        device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    data = load_live_states(data_path, frame_stack=frame_stack)
    n_samples = int(data["spatial"].shape[0])
    has_actions = "action_card_slot" in data

    model = build_model(variant=variant).to(device)
    state = load_state_dict_file(checkpoint_path)
    model.load_state_dict(state, strict=True)

    teacher = copy.deepcopy(model).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    sp_all = torch.from_numpy(data["spatial"]).to(device)
    gv_all = torch.from_numpy(data["global_vec"]).to(device)
    cm_all = torch.from_numpy(data["legal_card_mask"].astype(np.bool_)).to(device)
    tm_all = torch.from_numpy(data["legal_tile_mask"].astype(np.bool_)).to(device)
    ep_all = data["episode_id"]

    card_all = torch.from_numpy(data["action_card_slot"]).to(device) if has_actions else None
    zone_all = torch.from_numpy(data["action_zone_idx"]).to(device) if has_actions else None

    # Pre-index valid consecutive pairs (t, t+1) within the same episode for temporal smoothness.
    pair_indices = [i for i in range(n_samples - 1) if ep_all[i] == ep_all[i + 1]]

    epoch_losses: list[float] = []
    bs = max(1, min(batch_size, n_samples))

    for _epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        batch_losses = []

        for start in range(0, n_samples, bs):
            idx = perm[start : start + bs]
            sp_b = sp_all[idx]
            gv_b = gv_all[idx]
            cm_b = cm_all[idx]
            tm_b = tm_all[idx]

            sp_noisy, gv_noisy = _perturb_live_obs(sp_b, gv_b)

            with torch.no_grad():
                t_out = teacher(sp_b, gv_b)
                t_card_m, t_zone_m = apply_legal_masks(
                    t_out["card_logits"],
                    t_out["zone_logits"],
                    legal_card_mask=cm_b,
                    legal_tile_mask=tm_b,
                )
                t_card_probs = F.softmax(t_card_m, dim=-1).detach()
                t_zone_probs = F.softmax(t_zone_m, dim=-1).detach()

            if has_actions and card_all is not None and zone_all is not None:
                c_y = card_all[idx]
                z_y = zone_all[idx]
                s_out = model(sp_noisy, gv_noisy, card_choice=c_y)
                safe_cm = cm_b.clone()
                safe_cm[torch.arange(idx.shape[0], device=device), c_y] = True
                hand_ids = torch.round(gv_b[:, 4:8]).to(torch.long).cpu().tolist()
                spell_flags = [
                    is_card_spell(int(hand_ids[i][int(s) - 1])) if (1 <= int(s) <= 4 and int(hand_ids[i][int(s) - 1]) >= 0) else False
                    for i, s in enumerate(c_y.cpu().tolist())
                ]
                spell_mask = torch.tensor(spell_flags, dtype=torch.bool, device=device)
                s_card_m, s_zone_m = apply_legal_masks(
                    s_out["card_logits"],
                    s_out["zone_logits"],
                    legal_card_mask=safe_cm,
                    legal_tile_mask=tm_b,
                    is_spell_mask=spell_mask,
                )
                loss = F.cross_entropy(s_card_m, c_y)
                play_mask = c_y > 0
                if bool(play_mask.any()):
                    loss = loss + F.cross_entropy(s_zone_m[play_mask], z_y[play_mask])
                if anchor_kl > 0.0:
                    kl_card = F.kl_div(F.log_softmax(s_card_m, dim=-1), t_card_probs, reduction="batchmean")
                    loss = loss + anchor_kl * kl_card
            else:
                s_out = model(sp_noisy, gv_noisy)
                s_card_m, s_zone_m = apply_legal_masks(
                    s_out["card_logits"],
                    s_out["zone_logits"],
                    legal_card_mask=cm_b,
                    legal_tile_mask=tm_b,
                )
                kl_card = F.kl_div(F.log_softmax(s_card_m, dim=-1), t_card_probs, reduction="batchmean")
                kl_zone = F.kl_div(F.log_softmax(s_zone_m, dim=-1), t_zone_probs, reduction="batchmean")
                win_anchor = _derive_hp_win_anchor(gv_b)
                win_cal = F.binary_cross_entropy_with_logits(s_out["win_logit"].squeeze(-1), win_anchor)
                loss = anchor_kl * (kl_card + 0.5 * kl_zone) + 0.25 * win_cal

            # Temporal consistency on consecutive real phone frames (0.5s apart).
            if pair_indices and temp_consistency_coef > 0.0:
                sample_pairs = random.sample(pair_indices, k=min(len(pair_indices), bs))
                p0 = torch.tensor(sample_pairs, dtype=torch.long, device=device)
                p1 = p0 + 1
                o0 = model(sp_all[p0], gv_all[p0])
                o1 = model(sp_all[p1], gv_all[p1])
                win_diff = F.mse_loss(torch.sigmoid(o0["win_logit"]), torch.sigmoid(o1["win_logit"]))
                ex_diff = F.smooth_l1_loss(o0["enemy_elixir"], o1["enemy_elixir"])
                loss = loss + temp_consistency_coef * (win_diff + 0.05 * ex_diff)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            batch_losses.append(float(loss.detach().item()))

        epoch_losses.append(float(np.mean(batch_losses)) if batch_losses else 0.0)

    out_target = Path(out_path)
    if out_target.suffix.lower() != ".pt":
        out_target.mkdir(parents=True, exist_ok=True)
        ckpt_dst = out_target / "calibrated.pt"
    else:
        ckpt_dst = out_target

    atomic_save_state_dict(model, ckpt_dst)

    summary = {
        "input_checkpoint": str(Path(checkpoint_path)),
        "output_checkpoint": str(ckpt_dst),
        "samples": n_samples,
        "mode": "supervised_bc_plus_kl" if has_actions else "self_distillation_calibration",
        "epochs": epochs,
        "start_loss": epoch_losses[0] if epoch_losses else 0.0,
        "end_loss": epoch_losses[-1] if epoch_losses else 0.0,
    }
    report_path = ckpt_dst.with_suffix(".calibration.json")
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Slice 4 live USB phone sim-to-real calibration.")
    parser.add_argument("--checkpoint", required=True, help="Trained local .pt checkpoint to calibrate.")
    parser.add_argument("--data", required=True, help="Path to states.npz or directory of live captures.")
    parser.add_argument("--out", required=True, help="Output calibrated .pt path or directory.")
    parser.add_argument("--variant", default="final", help="Model architecture variant.")
    parser.add_argument("--frame-stack", type=int, default=FRAME_STACK, help="Number of stacked spatial frames.")
    parser.add_argument("--epochs", type=int, default=8, help="Calibration epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Minibatch size.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Calibration learning rate.")
    parser.add_argument("--anchor-kl", type=float, default=0.5, help="Teacher KL regularization strength.")
    parser.add_argument("--device", default=None, help="Device override (cpu or cuda).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = finetune_live(
        checkpoint_path=args.checkpoint,
        data_path=args.data,
        out_path=args.out,
        variant=args.variant,
        frame_stack=args.frame_stack,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        anchor_kl=args.anchor_kl,
        device_name=args.device,
        seed=args.seed,
    )
    print(
        f"[finetune_live] mode={summary['mode']} samples={summary['samples']} "
        f"start_loss={summary['start_loss']:.4f} end_loss={summary['end_loss']:.4f} "
        f"out={summary['output_checkpoint']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
