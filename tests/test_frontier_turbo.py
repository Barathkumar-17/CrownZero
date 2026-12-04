"""Unit tests for the Frontier Turbo math upgrades (CISPO, IMMD, OOMD, PACT) and multi-worker sim."""

from __future__ import annotations

from pathlib import Path

import torch

from audit.verify_submission import SubmissionVerifier
from ml.league_model import build_model
from ml.train_ppo_league import (
    CardQHead,
    apply_oomd_,
    policy_loss_per_sample,
    train_ppo_league,
)


def test_cispo_preserves_advantage_sign_above_clip_bound() -> None:
    """CISPO gradient w.r.t. ratio stays negative (increasing prob) for A > 0 even when r > 1 + eps_high."""
    ratio = torch.tensor([1.5], requires_grad=True)
    adv = torch.tensor([2.0])
    loss = policy_loss_per_sample(ratio, adv, clip_eps=0.2, loss_type="cispo", clip_eps_high=0.28)
    loss.backward()
    assert ratio.grad is not None
    assert float(ratio.grad.item()) < 0.0  # gradient descent increases ratio for positive advantage


def test_oomd_computes_optimistic_gradient() -> None:
    """apply_oomd_ updates grad to g_t + c * (g_t - g_{t-1}) and stores g_t."""
    lin = torch.nn.Linear(2, 1, bias=False)
    state: list[torch.Tensor | None] = []

    lin.weight.grad = torch.tensor([[1.0, 2.0]])
    apply_oomd_(lin, state, oomd_coef=1.0)
    assert torch.allclose(lin.weight.grad, torch.tensor([[1.0, 2.0]]))

    lin.weight.grad = torch.tensor([[3.0, 1.0]])
    apply_oomd_(lin, state, oomd_coef=1.0)
    # 2 * g_t - g_{t-1} = [2*3 - 1, 2*1 - 2] = [5.0, 0.0]
    assert torch.allclose(lin.weight.grad, torch.tensor([[5.0, 0.0]]))


def test_turbo_mini_training_and_strict_checkpoint_reload(tmp_path: Path) -> None:
    """End-to-end mini PPO run with CISPO + IMMD + OOMD + PACT + 2 workers saves a strict ClashRoyaleNet."""
    cfg = {
        "run_name": "turbo_smoke",
        "variant": "final",
        "num_envs": 2,
        "num_workers": 2,
        "rollout_steps": 16,
        "total_steps": 64,
        "ppo_epochs": 2,
        "minibatch_size": 16,
        "eval_episodes": 1,
        "eval_every_updates": 1,
        "stage1_steps": 16,
        "stage2_steps": 32,
        "use_league": True,
        "use_domain_rand": True,
        "policy_loss_type": "cispo",
        "clip_eps_high": 0.28,
        "magnet_mode": "immd",
        "magnet_reset_interval": 1,
        "oomd_coef": 0.5,
        "use_prefix_adv": True,
        "use_compile": False,
        "seed": 7,
    }
    summary = train_ppo_league(cfg, out_dir=tmp_path / "run", device_name="cpu", use_wandb=False)
    best_pt = Path(summary["best_ckpt"])
    assert best_pt.is_file()
    net = build_model("final")
    net.load_state_dict(torch.load(best_pt, map_location="cpu", weights_only=True), strict=True)


def test_submission_ast_scan_zero_hits() -> None:
    """New math upgrades in ml/ must pass audit/verify_submission.py AST scan cleanly."""
    repo = Path(__file__).resolve().parents[1]
    assert SubmissionVerifier.scan(repo) == []
