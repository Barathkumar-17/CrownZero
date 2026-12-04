"""Stage 0: behavioral-cloning warm-start of SpatialPolicyNet from blank weights.

Usage:
  python ml/train_bc.py --config ml/configs/bc.yaml [--seed S] [--max-minutes M]

Runs on synthetic data when `synthetic: true`; real data needs only a config change
(synthetic: false, data_dir: <folder of .npz matches>, see DATA_FORMAT.md). With a `raw:`
section (human_dir, yt_dir) the recordings are first converted into data_dir by
data/real_matches.py; see ml/configs/bc_real.yaml.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from ml.bc_data import BCDataset, list_matches, make_synthetic, split_matches  # noqa: E402
from ml.masks import NUM_CARD_CHOICES, WAIT_INDEX, apply_masks  # noqa: E402
from ml.model import SpatialPolicyNet, build_model, count_params, load_config  # noqa: E402

METRIC_KEYS = ["loss", "loss_card", "loss_zone", "loss_win", "loss_elixir",
               "card_acc", "wait_vs_play_acc", "play_card_acc", "zone_top1"]


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def card_class_weights(labels: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=NUM_CARD_CHOICES).float()
    w = labels.numel() / (NUM_CARD_CHOICES * counts.clamp(min=1.0))
    w[counts == 0] = 0.0
    return w


def compute_losses(
    model: SpatialPolicyNet, batch: Dict[str, torch.Tensor], loss_w: Dict[str, float],
    card_weight: Optional[torch.Tensor],
) -> Dict[str, torch.Tensor]:
    card_logits, zone_logits, win_logit, elix, _ = model.forward_core(batch["spatial"], batch["global_vec"], None)
    card_logits, zone_logits = apply_masks(card_logits, zone_logits, batch["card_mask"], batch["zone_mask"])
    card_y, zone_y = batch["card_label"], batch["zone_label"]
    play = card_y != WAIT_INDEX

    loss_card = F.cross_entropy(card_logits, card_y, weight=card_weight)
    zone_rows = zone_logits[torch.arange(card_y.shape[0]), card_y]  # zone row of the TRUE card
    if play.any():
        loss_zone = F.cross_entropy(zone_rows[play], zone_y[play])
    else:
        loss_zone = zone_rows.sum() * 0.0
    loss_win = F.binary_cross_entropy_with_logits(win_logit.squeeze(1), batch["win_label"])
    loss_elix = F.mse_loss(elix.squeeze(1), batch["enemy_elixir"])
    total = (loss_w["card"] * loss_card + loss_w["zone"] * loss_zone
             + loss_w["win"] * loss_win + loss_w["elixir"] * loss_elix)

    with torch.no_grad():
        pred = card_logits.argmax(1)
        stats = {
            "n": torch.tensor(float(card_y.numel())),
            "n_play": play.sum().float(),
            "card_correct": (pred == card_y).sum().float(),
            "wvp_correct": ((pred == WAIT_INDEX) == (card_y == WAIT_INDEX)).sum().float(),
            "play_card_correct": ((pred == card_y) & play).sum().float(),
            "zone_correct": ((zone_rows.argmax(1) == zone_y) & play).sum().float(),
        }
    return {"loss": total, "loss_card": loss_card, "loss_zone": loss_zone,
            "loss_win": loss_win, "loss_elixir": loss_elix, **stats}


class Meter:
    def __init__(self) -> None:
        self.sums: Dict[str, float] = {}
        self.batches = 0

    def add(self, out: Dict[str, torch.Tensor]) -> None:
        self.batches += 1
        for k, v in out.items():
            self.sums[k] = self.sums.get(k, 0.0) + float(v.detach())

    def summary(self) -> Dict[str, float]:
        s, b = self.sums, max(self.batches, 1)
        n, n_play = max(s.get("n", 0.0), 1.0), s.get("n_play", 0.0)
        res = {k: s.get(k, 0.0) / b for k in ["loss", "loss_card", "loss_zone", "loss_win", "loss_elixir"]}
        res["card_acc"] = s.get("card_correct", 0.0) / n
        res["wait_vs_play_acc"] = s.get("wvp_correct", 0.0) / n
        res["play_card_acc"] = s.get("play_card_correct", 0.0) / n_play if n_play else float("nan")
        res["zone_top1"] = s.get("zone_correct", 0.0) / n_play if n_play else float("nan")
        return res


@torch.no_grad()
def evaluate(model, loader, loss_w, card_weight) -> Dict[str, float]:
    model.eval()
    m = Meter()
    for batch in loader:
        m.add(compute_losses(model, batch, loss_w, card_weight))
    return m.summary()


def _init_wandb(cfg: Dict[str, Any], run_name: str):
    wb = cfg.get("wandb", {}) or {}
    if not wb.get("enabled", False):
        return None
    try:
        import wandb
    except ImportError:
        print("wandb.enabled is true but wandb is not installed; logging to stdout + CSV only")
        return None
    return wandb.init(project=wb.get("project"), entity=wb.get("entity"), mode=wb.get("mode", "offline"),
                      name=run_name, config=cfg)


def train(cfg: Dict[str, Any], seed: Optional[int] = None, max_minutes: Optional[float] = None) -> Dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    if seed is not None:
        cfg["seed"] = seed
    seed = int(cfg["seed"])
    seed_everything(seed)

    model_cfg = load_config(_resolve(cfg["model_config"]))
    data_dir = _resolve(cfg["data_dir"])
    if not cfg.get("synthetic", False) and cfg.get("raw"):
        from data.real_matches import build_processed  # lazy: synthetic runs never import it

        raw = cfg["raw"]
        written = build_processed(_resolve(raw["human_dir"]), _resolve(raw["yt_dir"]), out_dir=data_dir,
                                  arena=raw.get("arena"))
        print(f"built {len(written)} processed matches from recordings into {data_dir}")
    if cfg.get("synthetic", False) and not list_matches(data_dir):
        print(f"generating {cfg['synthetic_matches']} synthetic matches (T={cfg['synthetic_T']}) in {data_dir}")
        make_synthetic(int(cfg["synthetic_matches"]), int(cfg["synthetic_T"]), seed, data_dir)
    files = list_matches(data_dir)
    train_files, val_files = split_matches(files, float(cfg["val_split"]), seed)
    train_ds, val_ds = BCDataset(train_files), BCDataset(val_files)
    print(f"matches: {len(train_files)} train / {len(val_files)} val; frames: {len(train_ds)} / {len(val_ds)}")

    g = torch.Generator().manual_seed(seed)
    bs = int(cfg["batch_size"])
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=g, drop_last=False)
    val_dl = DataLoader(val_ds, batch_size=bs * 4, shuffle=False)

    model = build_model(model_cfg, seed=seed)
    print(f"model params: {count_params(model):,}")
    loss_w = {k: float(v) for k, v in cfg["loss_weights"].items()}
    card_weight = card_class_weights(train_ds.t["card_label"]) if cfg.get("class_balance", False) else None
    if card_weight is not None:
        print("card class weights:", [round(x, 3) for x in card_weight.tolist()])

    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    epochs = int(cfg["epochs"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(train_dl)))

    run_name = cfg["run_name"].format(N=cfg.get("ablation", 0), name=cfg.get("name", "bc"), S=seed)
    run_dir = _resolve(cfg["out_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved = {**cfg, "model": model_cfg["model"], "run_name_resolved": run_name}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    wb = _init_wandb(resolved, run_name)

    csv_path = run_dir / "metrics.csv"
    header = ["epoch", "lr", "samples_per_sec", "elapsed_min"] + [f"train_{k}" for k in METRIC_KEYS] + [f"val_{k}" for k in METRIC_KEYS]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(header)

    best_val, best_state, history = math.inf, None, []
    t_start = time.perf_counter()
    deadline = t_start + max_minutes * 60 if max_minutes else None
    stopped_early = False
    for epoch in range(1, epochs + 1):
        model.train()
        meter, n_seen, t_ep = Meter(), 0, time.perf_counter()
        for batch in train_dl:
            out = compute_losses(model, batch, loss_w, card_weight)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()
            sched.step()
            meter.add(out)
            n_seen += batch["card_label"].shape[0]
            if deadline and time.perf_counter() > deadline:
                stopped_early = True
                break
        sps = n_seen / max(time.perf_counter() - t_ep, 1e-9)
        tr = meter.summary()
        va = evaluate(model, val_dl, loss_w, card_weight)
        elapsed = (time.perf_counter() - t_start) / 60
        row = {"epoch": epoch, "lr": sched.get_last_lr()[0], "samples_per_sec": sps, "elapsed_min": elapsed,
               **{f"train_{k}": tr[k] for k in METRIC_KEYS}, **{f"val_{k}": va[k] for k in METRIC_KEYS}}
        history.append(row)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([row[h] for h in header])
        if wb is not None:
            wb.log(row, step=epoch)
        print(f"ep {epoch:>3} | train loss {tr['loss']:.4f} (card {tr['loss_card']:.4f} zone {tr['loss_zone']:.4f} "
              f"win {tr['loss_win']:.4f} elix {tr['loss_elixir']:.4f}) card_acc {tr['card_acc']:.3f} "
              f"| val loss {va['loss']:.4f} card_acc {va['card_acc']:.3f} wvp {va['wait_vs_play_acc']:.3f} "
              f"play_card {va['play_card_acc']:.3f} zone@1 {va['zone_top1']:.3f} | {sps:.0f} samples/s")
        if va["loss"] < best_val:
            best_val = va["loss"]
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, run_dir / "best.pt")
        if stopped_early:
            print(f"stopping: --max-minutes {max_minutes} reached")
            break

    if wb is not None:
        wb.finish()

    from export.export_ts import export

    best_model = build_model(model_cfg, seed=seed)
    best_model.load_state_dict(best_state)
    exp = export(model_cfg, tag=run_name, seed=seed, ckpt=run_dir / "best.pt", out_dir=run_dir, model=best_model)
    return {"run_dir": run_dir, "history": history, "best_val_loss": best_val, "export": exp,
            "minutes": (time.perf_counter() - t_start) / 60}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "ml" / "configs" / "bc.yaml"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    args = ap.parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    try:
        train(cfg, seed=args.seed, max_minutes=args.max_minutes)
    except Exception as e:
        real = sys.modules.get("data.real_matches")  # only loaded on the real-data path
        if real is None or not isinstance(e, real.EmptyDataError):
            raise
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
