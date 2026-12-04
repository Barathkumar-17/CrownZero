"""Blank-weight Curriculum PPO + Multi-Agent League Self-Play trainer.

CLI compatible with ml/colab/ablation_worker.ipynb:
    python ml/train_ppo_league.py --config <yaml> --out <dir>
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.league_model import (
    FRAME_STACK,
    NUM_ZONES,
    SINGLE_FRAME_CHANNELS,
    TACTICAL_COLS,
    ClashRoyaleNet,
    apply_legal_masks,
    build_model,
    infer_legal_card_mask,
    infer_legal_tile_mask,
    is_card_spell,
)


def atomic_save_state_dict(model: torch.nn.Module, dst: Path) -> None:
    """Atomically write a pure model state_dict (.pt)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, dst)


def load_local_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a local from-scratch checkpoint state_dict."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(blob, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in blob and isinstance(blob[key], dict):
                return blob[key]
        return blob
    raise ValueError(f"Unsupported checkpoint payload in {ckpt_path}")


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
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return dict(raw) if isinstance(raw, dict) else {}


def _make_scripted_opponent(kind: str, seed: int = 0) -> Any:
    """Lazily construct a scripted benchmark opponent from sim.league_opponents."""
    from sim.league_opponents import (
        BridgeSpamBot,
        HeavyBeatdownBot,
        PassiveBot,
        RandomBot,
    )

    key = kind.strip().lower()
    if key == "passive":
        return PassiveBot()
    if key in {"aggro", "fast", "rush"}:
        return BridgeSpamBot()
    if key in {"heavy", "tank"}:
        return HeavyBeatdownBot()
    if key == "random":
        return RandomBot(seed=seed)
    return PassiveBot()


class PolicyOpponent:
    """Adapter exposing a ClashRoyaleNet as a simulator opponent with .act(obs)."""

    def __init__(
        self,
        model: ClashRoyaleNet,
        frame_stack: int = FRAME_STACK,
        deterministic: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.frame_stack = max(1, int(frame_stack))
        self.deterministic = deterministic
        self.device = torch.device(device)
        self._frames: deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._last_time: float = -1.0

    def reset(self) -> None:
        self._frames.clear()
        self._last_time = -1.0
        self.model.reset_hidden()

    @torch.inference_mode()
    def act(self, obs: dict[str, np.ndarray]) -> dict[str, Any]:
        spatial = np.asarray(obs["spatial_grid"], dtype=np.float32)
        gvec = np.asarray(obs["global_vector"], dtype=np.float32)
        cur_time = float(gvec[1])
        if not self._frames or cur_time + 1e-4 < self._last_time:
            self._frames.clear()
            for _ in range(self.frame_stack):
                self._frames.append(spatial.copy())
            self.model.reset_hidden()
        else:
            self._frames.append(spatial.copy())
        self._last_time = cur_time

        stacked = (
            np.concatenate(list(self._frames), axis=0)
            if self.frame_stack > 1
            else spatial
        )
        wrapped_obs = {
            "spatial_grid": stacked,
            "global_vector": gvec,
            "legal_card_mask": obs.get("legal_card_mask"),
            "legal_tile_mask": obs.get("legal_tile_mask"),
        }
        if wrapped_obs["legal_card_mask"] is None:
            wrapped_obs.pop("legal_card_mask")
        if wrapped_obs["legal_tile_mask"] is None:
            wrapped_obs.pop("legal_tile_mask")

        res = self.model.select_action(wrapped_obs, deterministic=self.deterministic)
        return {
            "action_card_slot": int(res["action_card_slot"]),
            "action_zone_xy": [int(res["action_zone_xy"][0]), int(res["action_zone_xy"][1])],
        }


class FrameStackManager:
    """Maintains per-environment spatial frame stacks [N, 14*K, 16, 12]."""

    def __init__(self, num_envs: int, frame_stack: int = FRAME_STACK) -> None:
        self.num_envs = int(num_envs)
        self.frame_stack = max(1, int(frame_stack))
        self._buf = np.zeros(
            (self.num_envs, self.frame_stack, SINGLE_FRAME_CHANNELS, 16, 12),
            dtype=np.float32,
        )

    def reset_all(self, spatial_batch: np.ndarray) -> np.ndarray:
        for k in range(self.frame_stack):
            self._buf[:, k] = spatial_batch
        return self.current()

    def step_update(self, spatial_batch: np.ndarray, done_mask: np.ndarray) -> np.ndarray:
        if self.frame_stack > 1:
            self._buf[:, :-1] = self._buf[:, 1:]
        self._buf[:, -1] = spatial_batch
        for i, done in enumerate(done_mask):
            if done:
                for k in range(self.frame_stack):
                    self._buf[i, k] = spatial_batch[i]
        return self.current()

    def current(self) -> np.ndarray:
        if self.frame_stack == 1:
            return self._buf[:, 0].copy()
        return self._buf.reshape(self.num_envs, self.frame_stack * SINGLE_FRAME_CHANNELS, 16, 12).copy()


def _spell_mask_for_slots(global_batch: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    hand_ids = torch.round(global_batch[:, 4:8]).to(torch.long).cpu().tolist()
    slot_list = slots.cpu().tolist()
    flags = []
    for row_ids, slot in zip(hand_ids, slot_list):
        if 1 <= int(slot) <= 4:
            cid = int(row_ids[int(slot) - 1])
            flags.append(is_card_spell(cid) if cid >= 0 else False)
        else:
            flags.append(False)
    return torch.tensor(flags, dtype=torch.bool, device=global_batch.device)


def _sample_factored_actions(
    model: ClashRoyaleNet,
    spatial: torch.Tensor,
    global_vec: torch.Tensor,
    card_mask: torch.Tensor,
    tile_mask: torch.Tensor,
    use_legal_masks: bool = True,
    deterministic: bool = False,
) -> dict[str, torch.Tensor]:
    """Sample factored (card_slot, zone_idx) actions with exact log-probs and values."""
    encoded = model.encode(spatial, global_vec)
    ctx = encoded["ctx"]
    raw_card = encoded["card_logits"]
    assert ctx is not None and raw_card is not None

    if use_legal_masks:
        dummy_z = raw_card.new_zeros((raw_card.shape[0], NUM_ZONES))
        card_logits, _ = apply_legal_masks(raw_card, dummy_z, legal_card_mask=card_mask)
    else:
        card_logits = raw_card

    card_dist = torch.distributions.Categorical(logits=card_logits)
    if deterministic:
        card_action = torch.argmax(card_logits, dim=-1)
    else:
        card_action = card_dist.sample()
    card_logp = card_dist.log_prob(card_action)

    raw_zone = model.decode_zone_logits(encoded, card_choice=card_action)
    if use_legal_masks:
        spell_mask = _spell_mask_for_slots(global_vec, card_action)
        _, zone_logits = apply_legal_masks(
            card_logits,
            raw_zone,
            legal_tile_mask=tile_mask,
            is_spell_mask=spell_mask,
        )
    else:
        zone_logits = raw_zone

    zone_dist = torch.distributions.Categorical(logits=zone_logits)
    if deterministic:
        zone_action = torch.argmax(zone_logits, dim=-1)
    else:
        zone_action = zone_dist.sample()
    zone_logp = zone_dist.log_prob(zone_action)

    is_play = (card_action > 0).to(card_logp.dtype)
    joint_logp = card_logp + is_play * zone_logp
    value = model.value_head(ctx).squeeze(-1)

    return {
        "card_action": card_action,
        "zone_action": zone_action,
        "logp": joint_logp,
        "value": value,
    }


def _evaluate_factored_actions(
    model: ClashRoyaleNet,
    spatial: torch.Tensor,
    global_vec: torch.Tensor,
    card_mask: torch.Tensor,
    tile_mask: torch.Tensor,
    card_action: torch.Tensor,
    zone_action: torch.Tensor,
    use_legal_masks: bool = True,
) -> dict[str, torch.Tensor]:
    """Re-evaluate stored actions under current policy for PPO loss + aux heads."""
    out = model(spatial, global_vec, card_choice=card_action)
    card_logits = out["card_logits"]
    zone_logits = out["zone_logits"]

    if use_legal_masks:
        spell_mask = _spell_mask_for_slots(global_vec, card_action)
        card_logits, zone_logits = apply_legal_masks(
            card_logits,
            zone_logits,
            legal_card_mask=card_mask,
            legal_tile_mask=tile_mask,
            is_spell_mask=spell_mask,
        )

    card_dist = torch.distributions.Categorical(logits=card_logits)
    zone_dist = torch.distributions.Categorical(logits=zone_logits)

    card_logp = card_dist.log_prob(card_action)
    zone_logp = zone_dist.log_prob(zone_action)
    is_play = (card_action > 0).to(card_logp.dtype)

    joint_logp = card_logp + is_play * zone_logp
    entropy = card_dist.entropy() + is_play * zone_dist.entropy()

    return {
        "logp": joint_logp,
        "entropy": entropy,
        "value": out["value"].squeeze(-1),
        "win_logit": out["win_logit"].squeeze(-1),
        "enemy_elixir": out["enemy_elixir"].squeeze(-1),
    }


def _ppo_update(
    model: ClashRoyaleNet,
    optimizer: torch.optim.Optimizer,
    rollout: dict[str, torch.Tensor],
    ppo_epochs: int,
    minibatch_size: int,
    clip_eps: float,
    value_coef: float,
    entropy_coef: float,
    aux_win_coef: float,
    aux_elixir_coef: float,
    max_grad_norm: float,
    use_legal_masks: bool,
    use_aux_heads: bool,
) -> dict[str, float]:
    """Run clipped PPO minibatch epochs with optional auxiliary head losses."""
    model.train()
    total_samples = rollout["spatial"].shape[0]
    adv = rollout["advantages"]
    if total_samples > 1:
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    losses, pg_losses, vf_losses, entropies = [], [], [], []
    mb_size = max(1, min(minibatch_size, total_samples))

    for _ in range(ppo_epochs):
        perm = torch.randperm(total_samples, device=rollout["spatial"].device)
        for start in range(0, total_samples, mb_size):
            idx = perm[start : start + mb_size]
            ev = _evaluate_factored_actions(
                model,
                rollout["spatial"][idx],
                rollout["global_vec"][idx],
                rollout["card_mask"][idx],
                rollout["tile_mask"][idx],
                rollout["card_action"][idx],
                rollout["zone_action"][idx],
                use_legal_masks=use_legal_masks,
            )

            ratio = torch.exp(ev["logp"] - rollout["old_logp"][idx])
            mb_adv = adv[idx]
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
            pg_loss = -torch.min(surr1, surr2).mean()

            vf_loss = F.mse_loss(ev["value"], rollout["returns"][idx])
            ent_mean = ev["entropy"].mean()
            loss = pg_loss + value_coef * vf_loss - entropy_coef * ent_mean

            if use_aux_heads:
                win_valid = rollout["win_valid"][idx] > 0.5
                if bool(win_valid.any()) and aux_win_coef > 0.0:
                    win_loss = F.binary_cross_entropy_with_logits(
                        ev["win_logit"][win_valid],
                        rollout["win_target"][idx][win_valid],
                    )
                    loss = loss + aux_win_coef * win_loss
                ex_valid = rollout["elixir_valid"][idx] > 0.5
                if bool(ex_valid.any()) and aux_elixir_coef > 0.0:
                    ex_loss = F.mse_loss(
                        ev["enemy_elixir"][ex_valid],
                        rollout["elixir_target"][idx][ex_valid],
                    )
                    loss = loss + aux_elixir_coef * ex_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            losses.append(float(loss.detach().item()))
            pg_losses.append(float(pg_loss.detach().item()))
            vf_losses.append(float(vf_loss.detach().item()))
            entropies.append(float(ent_mean.detach().item()))

    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "vf_loss": float(np.mean(vf_losses)) if vf_losses else 0.0,
        "entropy": float(np.mean(entropies)) if entropies else 0.0,
    }


def _collect_rollout(
    vec_env: Any,
    model: ClashRoyaleNet,
    stack_mgr: FrameStackManager,
    obs: dict[str, np.ndarray],
    rollout_steps: int,
    gamma: float,
    gae_lambda: float,
    use_legal_masks: bool,
    device: torch.device,
    ep_returns_running: np.ndarray,
    completed_returns: list[float],
    completed_wins: list[float],
) -> tuple[dict[str, torch.Tensor], dict[str, np.ndarray]]:
    """Collect a vectorized rollout and compute GAE advantages and aux targets."""
    model.eval()
    num_envs = vec_env.num_envs
    c_in = SINGLE_FRAME_CHANNELS * stack_mgr.frame_stack

    buf_spatial = np.zeros((rollout_steps, num_envs, c_in, 16, 12), dtype=np.float32)
    buf_global = np.zeros((rollout_steps, num_envs, 20), dtype=np.float32)
    buf_cm = np.zeros((rollout_steps, num_envs, 5), dtype=np.bool_)
    buf_tm = np.zeros((rollout_steps, num_envs, 8, 12), dtype=np.bool_)
    buf_card = np.zeros((rollout_steps, num_envs), dtype=np.int64)
    buf_zone = np.zeros((rollout_steps, num_envs), dtype=np.int64)
    buf_logp = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_val = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_rew = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_done = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_elixir = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_elixir_valid = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_win = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    buf_win_valid = np.zeros((rollout_steps, num_envs), dtype=np.float32)

    ep_step_starts = [0 for _ in range(num_envs)]
    stacked = stack_mgr.current()

    for t in range(rollout_steps):
        gvec = obs["global_vector"]
        cm = obs.get("legal_card_mask")
        if cm is None:
            cm = infer_legal_card_mask(torch.from_numpy(gvec)).numpy()
        tm = obs.get("legal_tile_mask")
        if tm is None:
            tm = infer_legal_tile_mask(torch.from_numpy(stacked)).numpy()

        buf_spatial[t] = stacked
        buf_global[t] = gvec
        buf_cm[t] = cm.astype(np.bool_, copy=False)
        buf_tm[t] = tm.astype(np.bool_, copy=False)

        with torch.inference_mode():
            act_out = _sample_factored_actions(
                model,
                torch.from_numpy(stacked).to(device),
                torch.from_numpy(gvec).to(device),
                torch.from_numpy(buf_cm[t]).to(device),
                torch.from_numpy(buf_tm[t]).to(device),
                use_legal_masks=use_legal_masks,
                deterministic=False,
            )

        cards = act_out["card_action"].cpu().numpy()
        zones = act_out["zone_action"].cpu().numpy()
        buf_card[t] = cards
        buf_zone[t] = zones
        buf_logp[t] = act_out["logp"].cpu().numpy()
        buf_val[t] = act_out["value"].cpu().numpy()

        actions = [
            {
                "action_card_slot": int(cards[i]),
                "action_zone_xy": (
                    [0, 0]
                    if int(cards[i]) == 0
                    else [int(zones[i]) // TACTICAL_COLS, int(zones[i]) % TACTICAL_COLS]
                ),
            }
            for i in range(num_envs)
        ]

        next_obs, rewards, terminateds, truncateds, infos = vec_env.step(actions)
        dones = np.logical_or(terminateds, truncateds)

        buf_rew[t] = rewards
        buf_done[t] = dones.astype(np.float32)
        ep_returns_running += rewards

        for i in range(num_envs):
            info_i = infos[i]
            final_info = info_i.get("final_info", info_i) if dones[i] else info_i
            if "enemy_elixir" in final_info:
                buf_elixir[t, i] = float(np.clip(final_info["enemy_elixir"], 0.0, 10.0))
                buf_elixir_valid[t, i] = 1.0
            if dones[i]:
                win_val = float(final_info.get("win", 0.5))
                completed_returns.append(float(ep_returns_running[i]))
                completed_wins.append(win_val)
                buf_win[ep_step_starts[i] : t + 1, i] = win_val
                buf_win_valid[ep_step_starts[i] : t + 1, i] = 1.0
                ep_returns_running[i] = 0.0
                ep_step_starts[i] = t + 1

        stacked = stack_mgr.step_update(next_obs["spatial_grid"], dones)
        obs = next_obs

    with torch.inference_mode():
        enc_last = model.encode(
            torch.from_numpy(stacked).to(device),
            torch.from_numpy(obs["global_vector"]).to(device),
        )
        next_val = model.value_head(enc_last["ctx"]).squeeze(-1).cpu().numpy()

    advantages = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    last_gae = np.zeros((num_envs,), dtype=np.float32)
    for t in range(rollout_steps - 1, -1, -1):
        non_terminal = 1.0 - buf_done[t]
        next_v = next_val if t == rollout_steps - 1 else buf_val[t + 1]
        delta = buf_rew[t] + gamma * next_v * non_terminal - buf_val[t]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + buf_val

    flat_n = rollout_steps * num_envs
    batch = {
        "spatial": torch.from_numpy(buf_spatial.reshape(flat_n, c_in, 16, 12)).to(device),
        "global_vec": torch.from_numpy(buf_global.reshape(flat_n, 20)).to(device),
        "card_mask": torch.from_numpy(buf_cm.reshape(flat_n, 5)).to(device),
        "tile_mask": torch.from_numpy(buf_tm.reshape(flat_n, 8, 12)).to(device),
        "card_action": torch.from_numpy(buf_card.reshape(flat_n)).to(device),
        "zone_action": torch.from_numpy(buf_zone.reshape(flat_n)).to(device),
        "old_logp": torch.from_numpy(buf_logp.reshape(flat_n)).to(device),
        "advantages": torch.from_numpy(advantages.reshape(flat_n)).to(device),
        "returns": torch.from_numpy(returns.reshape(flat_n)).to(device),
        "win_target": torch.from_numpy(buf_win.reshape(flat_n)).to(device),
        "win_valid": torch.from_numpy(buf_win_valid.reshape(flat_n)).to(device),
        "elixir_target": torch.from_numpy(buf_elixir.reshape(flat_n)).to(device),
        "elixir_valid": torch.from_numpy(buf_elixir_valid.reshape(flat_n)).to(device),
    }
    return batch, obs


class LeagueManager:
    """Multi-agent self-play league: Main Agent vs 2 Exploiters + frozen snapshot pool."""

    def __init__(
        self,
        variant: str,
        frame_stack: int,
        lr: float,
        device: torch.device,
        max_snapshots: int = 8,
        seed: int = 42,
    ) -> None:
        self.variant = variant
        self.frame_stack = frame_stack
        self.device = device
        self.max_snapshots = max(2, int(max_snapshots))
        self.rng = np.random.default_rng(seed)

        self.exploiters: list[ClashRoyaleNet] = [
            build_model(variant=variant).to(device),
            build_model(variant=variant).to(device),
        ]
        self.exploiter_opts: list[torch.optim.Optimizer] = [
            torch.optim.Adam(exp.parameters(), lr=lr, eps=1e-5) for exp in self.exploiters
        ]
        self.snapshots: list[dict[str, torch.Tensor]] = []
        self.snapshot_losses: list[float] = []

    def add_snapshot(self, model: ClashRoyaleNet) -> None:
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.snapshots.append(state)
        self.snapshot_losses.append(0.5)
        if len(self.snapshots) > self.max_snapshots:
            self.snapshots.pop(0)
            self.snapshot_losses.pop(0)

    def seed_exploiters_from(self, main_model: ClashRoyaleNet) -> None:
        """Clone current main weights into exploiter 0 while keeping exploiter 1 fresh."""
        state = {k: v.detach().cpu().clone() for k, v in main_model.state_dict().items()}
        self.exploiters[0].load_state_dict(state, strict=True)

    def sample_opponent(self, seed: int) -> Any:
        """Sample a league opponent: active exploiter, PFSP snapshot, or scripted bot."""
        roll = float(self.rng.random())
        if roll < 0.45:
            idx = int(self.rng.integers(0, len(self.exploiters)))
            clone = build_model(variant=self.variant).to("cpu")
            clone.load_state_dict(
                {k: v.detach().cpu().clone() for k, v in self.exploiters[idx].state_dict().items()},
                strict=True,
            )
            clone.eval()
            return PolicyOpponent(clone, frame_stack=self.frame_stack, deterministic=False, device="cpu")
        if roll < 0.80 and self.snapshots:
            # Prioritized Fictitious Self-Play (PFSP) weighting toward tougher snapshots.
            priorities = np.asarray([max(0.1, 1.0 - s) ** 2 for s in self.snapshot_losses], dtype=np.float64)
            probs = priorities / priorities.sum()
            snap_idx = int(self.rng.choice(len(self.snapshots), p=probs))
            clone = build_model(variant=self.variant).to("cpu")
            clone.load_state_dict(self.snapshots[snap_idx], strict=True)
            clone.eval()
            return PolicyOpponent(clone, frame_stack=self.frame_stack, deterministic=False, device="cpu")
        scripted_pool = ("passive", "aggro", "heavy")
        chosen = scripted_pool[int(self.rng.integers(0, len(scripted_pool)))]
        return _make_scripted_opponent(chosen, seed=seed)


@torch.inference_mode()
def evaluate_policy(
    model: ClashRoyaleNet,
    eval_episodes: int,
    frame_stack: int,
    reward_config: dict[str, float] | None,
    use_domain_rand: bool,
    seed: int,
    device: torch.device,
    opponents: tuple[str, ...] = ("passive", "aggro", "heavy"),
) -> dict[str, float]:
    """Evaluate a policy deterministically against benchmark opponents."""
    from sim.league_domain_rand import DomainRandomizationWrapper
    from sim.league_env import ClashRoyaleEnv

    model.eval()
    wins: list[float] = []
    returns: list[float] = []
    n_eps = max(1, int(eval_episodes))

    for ep in range(n_eps):
        opp_name = opponents[ep % len(opponents)]
        opp = _make_scripted_opponent(opp_name, seed=seed + ep)
        base = ClashRoyaleEnv(opponent=opp, reward_config=reward_config, seed=seed + ep * 17)
        env = DomainRandomizationWrapper(base, seed=seed + ep * 17) if use_domain_rand else base
        obs, _ = env.reset(seed=seed + ep * 17)
        frames: deque[np.ndarray] = deque(maxlen=max(1, frame_stack))
        for _ in range(max(1, frame_stack)):
            frames.append(obs["spatial_grid"].copy())

        ep_ret = 0.0
        done = False
        last_info: dict[str, Any] = {}
        while not done:
            stacked = np.concatenate(list(frames), axis=0) if frame_stack > 1 else obs["spatial_grid"]
            sp_t = torch.from_numpy(stacked).unsqueeze(0).to(device)
            gv_t = torch.from_numpy(obs["global_vector"]).unsqueeze(0).to(device)
            cm = obs.get("legal_card_mask")
            tm = obs.get("legal_tile_mask")
            cm_t = torch.from_numpy(cm.astype(np.bool_)).unsqueeze(0).to(device) if cm is not None else infer_legal_card_mask(gv_t)
            tm_t = torch.from_numpy(tm.astype(np.bool_)).unsqueeze(0).to(device) if tm is not None else infer_legal_tile_mask(sp_t)

            act_out = _sample_factored_actions(
                model,
                sp_t,
                gv_t,
                cm_t,
                tm_t,
                use_legal_masks=True,
                deterministic=True,
            )
            slot = int(act_out["card_action"].item())
            z_idx = int(act_out["zone_action"].item())
            action = {
                "action_card_slot": slot,
                "action_zone_xy": [0, 0] if slot == 0 else [z_idx // TACTICAL_COLS, z_idx % TACTICAL_COLS],
            }
            obs, reward, terminated, truncated, last_info = env.step(action)
            ep_ret += float(reward)
            done = bool(terminated or truncated)
            frames.append(obs["spatial_grid"].copy())

        wins.append(float(last_info.get("win", 0.5)))
        returns.append(ep_ret)

    return {
        "win_rate": float(np.mean(wins)),
        "mean_return": float(np.mean(returns)),
        "episodes": float(n_eps),
    }


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "run"


def _assign_stage_opponents(
    vec_env: Any,
    stage: int,
    league: LeagueManager | None,
    seed: int,
) -> None:
    """Configure opponents on all sub-envs for Curriculum Stage 1, 2, or 3."""
    for i in range(vec_env.num_envs):
        if stage == 1:
            opp = _make_scripted_opponent("passive", seed=seed + i)
        elif stage == 2:
            kind = "aggro" if (i % 2 == 0) else "heavy"
            opp = _make_scripted_opponent(kind, seed=seed + i)
        else:
            if league is not None:
                opp = league.sample_opponent(seed=seed + i)
            else:
                kind = ("passive", "aggro", "heavy")[i % 3]
                opp = _make_scripted_opponent(kind, seed=seed + i)
        vec_env.set_opponent(opp, env_idx=i)


def train_ppo_league(
    config: dict[str, Any],
    out_dir: str | Path,
    init_ckpt: str | Path | None = None,
    eval_episodes_override: int | None = None,
    total_steps_override: int | None = None,
    audit_logs_dir: str | Path | None = None,
    device_name: str | None = None,
    use_wandb: bool = True,
) -> dict[str, Any]:
    """Run Curriculum PPO (+ optional Multi-Agent League Self-Play) from blank weights."""
    from sim.league_env import VectorizedClashEnv

    seed = int(config.get("seed", 42))
    set_seed(seed)
    device = torch.device(
        device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    run_name = str(config.get("run_name", "Final Checkpoint"))
    variant = str(config.get("variant", "final"))
    frame_stack = int(config.get("frame_stack", FRAME_STACK))
    num_envs = int(config.get("num_envs", 4))
    rollout_steps = int(config.get("rollout_steps", 128))
    total_steps = int(total_steps_override if total_steps_override is not None else config.get("total_steps", 200_000))
    ppo_epochs = int(config.get("ppo_epochs", 4))
    minibatch_size = int(config.get("minibatch_size", 128))
    lr = float(config.get("lr", 3e-4))
    gamma = float(config.get("gamma", 0.99))
    gae_lambda = float(config.get("gae_lambda", 0.95))
    clip_eps = float(config.get("clip_eps", 0.2))
    value_coef = float(config.get("value_coef", 0.5))
    entropy_coef = float(config.get("entropy_coef", 0.01))
    aux_win_coef = float(config.get("aux_win_coef", 0.25))
    aux_elixir_coef = float(config.get("aux_elixir_coef", 0.05))
    max_grad_norm = float(config.get("max_grad_norm", 0.5))

    use_legal_masks = bool(config.get("use_legal_masks", True))
    use_domain_rand = bool(config.get("use_domain_rand", False))
    use_aux_heads = bool(config.get("use_aux_heads", True))
    use_league = bool(config.get("use_league", False))
    reward_config = config.get("reward_config")

    stage1_steps = int(config.get("stage1_steps", max(1, total_steps // 4)))
    stage2_steps = int(config.get("stage2_steps", max(1, (total_steps * 2) // 3)))
    stage1_win_threshold = float(config.get("stage1_win_threshold", 0.70))
    stage2_win_threshold = float(config.get("stage2_win_threshold", 0.60))
    eval_every_updates = max(1, int(config.get("eval_every_updates", 5)))
    eval_episodes = int(eval_episodes_override if eval_episodes_override is not None else config.get("eval_episodes", 6))
    league_snapshot_interval = max(1, int(config.get("league_snapshot_interval", 5)))
    league_exploiter_interval = max(1, int(config.get("league_exploiter_interval", 4)))

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model = build_model(variant=variant).to(device)
    if init_ckpt is not None:
        state = load_local_state_dict(init_ckpt)
        model.load_state_dict(state, strict=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    vec_env = VectorizedClashEnv(
        num_envs=num_envs,
        opponent=_make_scripted_opponent("passive", seed=seed),
        reward_config=reward_config,
        domain_rand=use_domain_rand,
        seed=seed,
        auto_reset=True,
    )
    stack_mgr = FrameStackManager(num_envs=num_envs, frame_stack=frame_stack)
    obs, _ = vec_env.reset(seed=seed)
    stack_mgr.reset_all(obs["spatial_grid"])

    league: LeagueManager | None = None
    exploiter_env: Any = None
    exploiter_stack: FrameStackManager | None = None
    exploiter_obs: dict[str, np.ndarray] | None = None
    if use_league:
        league = LeagueManager(
            variant=variant,
            frame_stack=frame_stack,
            lr=lr,
            device=device,
            seed=seed + 999,
        )
        league.add_snapshot(model)

    wb_run = None
    if use_wandb and any(k.startswith("WANDB_") for k in os.environ):  # wandb reads its own login from these
        try:
            import wandb  # type: ignore

            wb_run = wandb.init(
                project=os.environ.get("WANDB_PROJECT", str(config.get("wandb_project", "clash-ai-ppo"))),
                name=os.environ.get("WANDB_NAME", run_name),
                config=config,
                reinit=True,
            )
        except Exception:
            wb_run = None

    metrics_csv = out_path / "metrics.csv"
    audit_dir_cfg = audit_logs_dir if audit_logs_dir is not None else config.get("audit_logs_dir")
    audit_csv = (Path(audit_dir_cfg) / f"{_slugify(run_name)}.csv") if audit_dir_cfg else None
    if audit_csv is not None:
        audit_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["run_name", "step", "loss", "reward", "win_rate", "mean_return", "episodes"]
    best_win_rate = -1.0
    stage = 1
    env_steps = 0
    update_idx = 0
    ep_returns_running = np.zeros(num_envs, dtype=np.float32)
    completed_returns: list[float] = []
    completed_wins: list[float] = []
    last_eval = {"win_rate": 0.0, "mean_return": 0.0, "episodes": 0.0}
    last_loss = 0.0

    steps_per_update = max(1, num_envs * rollout_steps)
    total_updates = max(1, int(np.ceil(total_steps / steps_per_update)))

    with metrics_csv.open("w", newline="", encoding="utf-8") as mf:
        writer = csv.DictWriter(mf, fieldnames=fieldnames)
        writer.writeheader()

        audit_handle = audit_csv.open("w", newline="", encoding="utf-8") if audit_csv is not None else None
        audit_writer = csv.DictWriter(audit_handle, fieldnames=fieldnames) if audit_handle is not None else None
        if audit_writer is not None:
            audit_writer.writeheader()

        try:
            for update_idx in range(1, total_updates + 1):
                rollout, obs = _collect_rollout(
                    vec_env=vec_env,
                    model=model,
                    stack_mgr=stack_mgr,
                    obs=obs,
                    rollout_steps=rollout_steps,
                    gamma=gamma,
                    gae_lambda=gae_lambda,
                    use_legal_masks=use_legal_masks,
                    device=device,
                    ep_returns_running=ep_returns_running,
                    completed_returns=completed_returns,
                    completed_wins=completed_wins,
                )
                env_steps += steps_per_update

                ppo_stats = _ppo_update(
                    model=model,
                    optimizer=optimizer,
                    rollout=rollout,
                    ppo_epochs=ppo_epochs,
                    minibatch_size=minibatch_size,
                    clip_eps=clip_eps,
                    value_coef=value_coef,
                    entropy_coef=entropy_coef,
                    aux_win_coef=aux_win_coef,
                    aux_elixir_coef=aux_elixir_coef,
                    max_grad_norm=max_grad_norm,
                    use_legal_masks=use_legal_masks,
                    use_aux_heads=use_aux_heads,
                )
                last_loss = ppo_stats["loss"]

                # Stage 3 Multi-Agent League Self-Play: periodically train an Exploiter vs Main.
                if stage == 3 and league is not None:
                    if update_idx % league_snapshot_interval == 0:
                        league.add_snapshot(model)
                    if update_idx % league_exploiter_interval == 0:
                        exp_idx = (update_idx // league_exploiter_interval) % len(league.exploiters)
                        frozen_main = copy.deepcopy(model).to("cpu").eval()
                        main_opp = PolicyOpponent(
                            frozen_main, frame_stack=frame_stack, deterministic=False, device="cpu"
                        )
                        if exploiter_env is None:
                            exploiter_env = VectorizedClashEnv(
                                num_envs=max(1, min(2, num_envs)),
                                opponent=main_opp,
                                reward_config=reward_config,
                                domain_rand=False,
                                seed=seed + 5000,
                                auto_reset=True,
                            )
                            exploiter_stack = FrameStackManager(exploiter_env.num_envs, frame_stack=frame_stack)
                            exploiter_obs, _ = exploiter_env.reset(seed=seed + 5000)
                            exploiter_stack.reset_all(exploiter_obs["spatial_grid"])
                        else:
                            exploiter_env.set_opponent(main_opp)
                        assert exploiter_stack is not None and exploiter_obs is not None
                        exp_roll, exploiter_obs = _collect_rollout(
                            vec_env=exploiter_env,
                            model=league.exploiters[exp_idx],
                            stack_mgr=exploiter_stack,
                            obs=exploiter_obs,
                            rollout_steps=max(16, rollout_steps // 2),
                            gamma=gamma,
                            gae_lambda=gae_lambda,
                            use_legal_masks=use_legal_masks,
                            device=device,
                            ep_returns_running=np.zeros(exploiter_env.num_envs, dtype=np.float32),
                            completed_returns=[],
                            completed_wins=[],
                        )
                        _ppo_update(
                            model=league.exploiters[exp_idx],
                            optimizer=league.exploiter_opts[exp_idx],
                            rollout=exp_roll,
                            ppo_epochs=max(1, ppo_epochs // 2),
                            minibatch_size=minibatch_size,
                            clip_eps=clip_eps,
                            value_coef=value_coef,
                            entropy_coef=entropy_coef,
                            aux_win_coef=aux_win_coef,
                            aux_elixir_coef=aux_elixir_coef,
                            max_grad_norm=max_grad_norm,
                            use_legal_masks=use_legal_masks,
                            use_aux_heads=use_aux_heads,
                        )
                    _assign_stage_opponents(vec_env, stage=3, league=league, seed=seed + update_idx * 13)

                # Curriculum progression across Stage 1 -> Stage 2 -> Stage 3.
                recent_win = float(np.mean(completed_wins[-20:])) if completed_wins else 0.0
                if stage == 1 and (env_steps >= stage1_steps or (len(completed_wins) >= 10 and recent_win >= stage1_win_threshold)):
                    stage = 2
                    _assign_stage_opponents(vec_env, stage=2, league=league, seed=seed + update_idx * 7)
                elif stage == 2 and use_league and (
                    env_steps >= stage2_steps or (len(completed_wins) >= 20 and recent_win >= stage2_win_threshold)
                ):
                    stage = 3
                    if league is not None:
                        league.seed_exploiters_from(model)
                        league.add_snapshot(model)
                    _assign_stage_opponents(vec_env, stage=3, league=league, seed=seed + update_idx * 11)

                should_eval = (update_idx % eval_every_updates == 0) or (update_idx == total_updates)
                if should_eval:
                    last_eval = evaluate_policy(
                        model=model,
                        eval_episodes=eval_episodes,
                        frame_stack=frame_stack,
                        reward_config=reward_config,
                        use_domain_rand=use_domain_rand,
                        seed=seed + update_idx * 31,
                        device=device,
                    )
                    if last_eval["win_rate"] >= best_win_rate:
                        best_win_rate = last_eval["win_rate"]
                        atomic_save_state_dict(model, out_path / "best.pt")

                atomic_save_state_dict(model, out_path / "latest.pt")

                mean_roll_rew = float(np.mean(completed_returns[-20:])) if completed_returns else float(rollout["returns"].mean().item())
                logged_episodes = int(last_eval["episodes"]) if last_eval["episodes"] > 0 else max(1, len(completed_returns))
                logged_win = last_eval["win_rate"] if last_eval["episodes"] > 0 else recent_win
                logged_ret = last_eval["mean_return"] if last_eval["episodes"] > 0 else mean_roll_rew

                row = {
                    "run_name": run_name,
                    "step": env_steps,
                    "loss": f"{last_loss:.6f}",
                    "reward": f"{mean_roll_rew:.4f}",
                    "win_rate": f"{logged_win:.4f}",
                    "mean_return": f"{logged_ret:.4f}",
                    "episodes": str(logged_episodes),
                }
                writer.writerow(row)
                mf.flush()
                if audit_writer is not None and audit_handle is not None:
                    audit_writer.writerow(row)
                    audit_handle.flush()

                if wb_run is not None:
                    wb_run.log(
                        {
                            "step": env_steps,
                            "stage": stage,
                            "train/loss": last_loss,
                            "train/pg_loss": ppo_stats["pg_loss"],
                            "train/vf_loss": ppo_stats["vf_loss"],
                            "train/entropy": ppo_stats["entropy"],
                            "train/reward": mean_roll_rew,
                            "eval/win_rate": logged_win,
                            "eval/mean_return": logged_ret,
                            "episodes": logged_episodes,
                        }
                    )
        finally:
            if audit_handle is not None:
                audit_handle.close()

    atomic_save_state_dict(model, out_path / "final.pt")
    vec_env.close()
    if exploiter_env is not None:
        exploiter_env.close()
    if wb_run is not None:
        wb_run.finish()

    return {
        "run_name": run_name,
        "final_ckpt": str(out_path / "final.pt"),
        "best_ckpt": str(out_path / "best.pt"),
        "metrics_csv": str(metrics_csv),
        "audit_csv": str(audit_csv) if audit_csv is not None else None,
        "env_steps": env_steps,
        "final_stage": stage,
        "last_loss": last_loss,
        "win_rate": last_eval["win_rate"],
        "mean_return": last_eval["mean_return"],
        "episodes": int(last_eval["episodes"]),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Curriculum PPO + Multi-Agent League Self-Play trainer.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--out", required=True, help="Output directory for checkpoints and CSV metrics.")
    parser.add_argument("--init-ckpt", default=None, help="Optional local from-scratch BC warm-start .pt checkpoint.")
    parser.add_argument("--eval-episodes", type=int, default=None, help="Override eval episode count.")
    parser.add_argument("--total-steps", type=int, default=None, help="Override total environment steps.")
    parser.add_argument("--audit-logs-dir", default=None, help="Optional directory to also write audit W&B CSV logs.")
    parser.add_argument("--device", default=None, help="Device override (cpu or cuda).")
    parser.add_argument("--seed", type=int, default=None, help="Seed override.")
    parser.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_yaml_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed

    summary = train_ppo_league(
        config=cfg,
        out_dir=args.out,
        init_ckpt=args.init_ckpt,
        eval_episodes_override=args.eval_episodes,
        total_steps_override=args.total_steps,
        audit_logs_dir=args.audit_logs_dir,
        device_name=args.device,
        use_wandb=not args.no_wandb,
    )
    print(
        f"[ppo] done run={summary['run_name']!r} steps={summary['env_steps']} stage={summary['final_stage']} "
        f"win_rate={summary['win_rate']:.4f} mean_return={summary['mean_return']:.4f} ckpt={summary['final_ckpt']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
