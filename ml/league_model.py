"""Compact from-scratch neural policy for PS-AI-02 Clash Royale.

Pure PyTorch layers with standard legal-action logit masking (-1e9).
Zero pretrained weights, zero external AI APIs, zero gameplay heuristics.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF_MASK = -1e9
SINGLE_FRAME_CHANNELS = 14
FRAME_STACK = 4
STACKED_CHANNELS = SINGLE_FRAME_CHANNELS * FRAME_STACK  # 56
SPATIAL_HEIGHT = 16
SPATIAL_WIDTH = 12
TACTICAL_ROWS = 8
TACTICAL_COLS = 12
NUM_ZONES = TACTICAL_ROWS * TACTICAL_COLS  # 96
GLOBAL_DIM = 20
NUM_CARD_CHOICES = 5
NUM_DECK_CARDS = 8
EMPTY_CARD_TOKEN = NUM_DECK_CARDS  # 8
WAIT_CARD_TOKEN = NUM_DECK_CARDS + 1  # 9
CARD_VOCAB_SIZE = NUM_DECK_CARDS + 2  # 10

_DECK_CACHE: dict[str, Any] | None = None


def _load_deck_meta() -> dict[str, Any]:
    """Load card names and spell flags from the frozen state schema."""
    global _DECK_CACHE
    if _DECK_CACHE is None:
        schema_path = Path(__file__).resolve().parents[1] / "contracts" / "state_schema.json"
        payload = json.loads(schema_path.read_text(encoding="utf-8"))
        cards = payload["deck_config"]["cards"]
        _DECK_CACHE = {
            "name_by_id": {int(c["id"]): str(c["name"]) for c in cards},
            "is_spell_by_id": {int(c["id"]): bool(c["is_spell"]) for c in cards},
            "cost_by_id": {int(c["id"]): float(c["cost"]) for c in cards},
            "schema_version": str(payload.get("version", "1.0.0")),
        }
    return _DECK_CACHE


def is_card_spell(card_id: int) -> bool:
    """Return whether a schema card id is a spell (can target any tile)."""
    return _load_deck_meta()["is_spell_by_id"].get(int(card_id), False)


def card_name_from_id(card_id: int) -> str | None:
    """Return canonical schema card name for a deck card id."""
    return _load_deck_meta()["name_by_id"].get(int(card_id))


def infer_legal_card_mask(global_vector: torch.Tensor) -> torch.Tensor:
    """Derive [B, 5] legal card mask from elixir and hand costs in global_vector."""
    elixir = global_vector[:, 0:1]
    hand_ids = global_vector[:, 4:8]
    hand_costs = global_vector[:, 8:12]
    playable = (hand_ids >= 0.0) & (hand_costs <= elixir + 1e-4)
    wait_col = torch.ones((global_vector.shape[0], 1), dtype=torch.bool, device=global_vector.device)
    return torch.cat([wait_col, playable], dim=1)


def infer_legal_tile_mask(spatial: torch.Tensor) -> torch.Tensor:
    """Derive [B, 8, 12] troop placement mask from channel 13 of latest frame."""
    # Latest frame occupies the last 14 channels when stacked (or all 14 for single frame).
    placement = spatial[:, -1, :, :]  # [B, 16, 12]
    bsz = placement.shape[0]
    paired = placement.reshape(bsz, TACTICAL_ROWS, 2, TACTICAL_COLS)
    return (paired.amin(dim=2) > 0.5)


def apply_legal_masks(
    card_logits: torch.Tensor,
    zone_logits: torch.Tensor,
    legal_card_mask: torch.Tensor | np.ndarray | None = None,
    legal_tile_mask: torch.Tensor | np.ndarray | None = None,
    is_spell_mask: torch.Tensor | np.ndarray | bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask illegal card slots and non-spell troop tiles with -1e9.

    Supports both unbatched ([5], [96]) and batched ([B, 5], [B, 96]) tensors.
    """
    squeeze_card = card_logits.ndim == 1
    squeeze_zone = zone_logits.ndim == 1
    c_logits = card_logits.unsqueeze(0) if squeeze_card else card_logits
    z_logits = zone_logits.unsqueeze(0) if squeeze_zone else zone_logits
    bsz = c_logits.shape[0]
    device = c_logits.device
    mask_fill = torch.tensor(NEG_INF_MASK, dtype=c_logits.dtype, device=device)

    if legal_card_mask is not None:
        cm = torch.as_tensor(legal_card_mask, device=device)
        if cm.ndim == 1:
            cm = cm.unsqueeze(0).expand(bsz, -1)
        cm_bool = cm.to(torch.bool).clone()
        # Slot 0 (wait_noop) is always legal per state_schema.json.
        cm_bool[:, 0] = True
        c_logits = torch.where(cm_bool, c_logits, mask_fill)

    if legal_tile_mask is not None:
        tm = torch.as_tensor(legal_tile_mask, device=device)
        if tm.ndim == 2 and tm.shape == (TACTICAL_ROWS, TACTICAL_COLS):
            tm = tm.reshape(1, NUM_ZONES).expand(bsz, -1)
        elif tm.ndim == 3 and tm.shape[1:] == (TACTICAL_ROWS, TACTICAL_COLS):
            tm = tm.reshape(bsz, NUM_ZONES)
        elif tm.ndim == 1 and tm.shape[0] == NUM_ZONES:
            tm = tm.unsqueeze(0).expand(bsz, -1)
        tm_bool = tm.to(torch.bool)

        if is_spell_mask is not None:
            if isinstance(is_spell_mask, bool):
                spell_bool = torch.full((bsz, 1), is_spell_mask, dtype=torch.bool, device=device)
            else:
                sm = torch.as_tensor(is_spell_mask, device=device, dtype=torch.bool)
                if sm.ndim == 0:
                    spell_bool = sm.reshape(1, 1).expand(bsz, 1)
                elif sm.ndim == 1:
                    spell_bool = sm.unsqueeze(1)
                else:
                    spell_bool = sm
            effective_tile = torch.where(spell_bool, torch.ones_like(tm_bool), tm_bool)
        else:
            effective_tile = tm_bool

        # Guard against all-zero tile mask so softmax never produces NaN.
        any_valid = effective_tile.any(dim=1, keepdim=True)
        effective_tile = torch.where(any_valid, effective_tile, torch.ones_like(effective_tile))
        z_mask_fill = torch.tensor(NEG_INF_MASK, dtype=z_logits.dtype, device=device)
        z_logits = torch.where(effective_tile, z_logits, z_mask_fill)

    if squeeze_card:
        c_logits = c_logits.squeeze(0)
    if squeeze_zone:
        z_logits = z_logits.squeeze(0)
    return c_logits, z_logits


class _ResidualBlock(nn.Module):
    """Lightweight pre-groupnorm residual convolution block."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + x)


class ClashRoyaleNet(nn.Module):
    """Factored spatial-temporal policy and value network for Clash Royale.

    Variants:
        - "final": ResNet-CNN (16x12 -> 8x12) + Global/Card MLP + residual GRU +
          Card-Conditioned FiLM Spatial Zone Head + Win-Prob & Enemy-Elixir heads.
        - "spatial_cnn": ResNet-CNN + Global MLP without GRU or FiLM conditioning.
        - "sparse_mlp": Flat MLP baseline without spatial convolutions or GRU.
    """

    def __init__(
        self,
        variant: str = "final",
        hidden_dim: int = 256,
        card_emb_dim: int = 32,
        spatial_channels: int = 48,
    ) -> None:
        super().__init__()
        norm_variant = variant.strip().lower()
        if norm_variant in {"final", "league_final", "domain_rand"}:
            norm_variant = "final"
        elif norm_variant in {"spatial_cnn", "masked_cnn"}:
            norm_variant = "spatial_cnn"
        elif norm_variant == "sparse_mlp":
            norm_variant = "sparse_mlp"
        else:
            raise ValueError(f"Unknown model variant: {variant!r}")

        self.variant = norm_variant
        self.hidden_dim = hidden_dim
        self.card_emb_dim = card_emb_dim
        self.spatial_channels = spatial_channels
        self.use_gru = norm_variant == "final"
        self.use_film = norm_variant == "final"
        self.use_cnn = norm_variant in {"final", "spatial_cnn"}

        # Shared card and slot embeddings (read from global_vector slots 4..7 and 12).
        self.card_embedding = nn.Embedding(CARD_VOCAB_SIZE, card_emb_dim)
        self.slot_embedding = nn.Embedding(NUM_CARD_CHOICES, card_emb_dim)

        global_in_dim = GLOBAL_DIM + 5 * card_emb_dim
        self.global_mlp = nn.Sequential(
            nn.Linear(global_in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 192),
            nn.LayerNorm(192),
            nn.SiLU(inplace=True),
        )

        if self.use_cnn:
            c = spatial_channels
            self.spatial_c2 = c
            # Stride (2, 1) stem maps the 16x12 arena grid directly onto the 8x12 tactical grid.
            self.stem = nn.Sequential(
                nn.Conv2d(STACKED_CHANNELS, c, kernel_size=3, stride=(2, 1), padding=1, bias=False),
                nn.GroupNorm(8, c),
                nn.SiLU(inplace=True),
            )
            self.res1 = _ResidualBlock(c, groups=8)
            self.res2 = _ResidualBlock(c, groups=8)
            self.spatial_pool_proj = nn.Sequential(
                nn.Linear(c * 2, 192),
                nn.LayerNorm(192),
                nn.SiLU(inplace=True),
            )
            fusion_in_dim = 192 + 192
        else:
            # Sparse MLP baseline pools the 16x12 grid to 4x3 before flattening.
            self.spatial_c2 = 0
            self.mlp_pool = nn.AvgPool2d(kernel_size=(4, 4), stride=(4, 4))
            pooled_dim = STACKED_CHANNELS * 4 * 3  # 672
            self.spatial_mlp = nn.Sequential(
                nn.Linear(pooled_dim, 384),
                nn.LayerNorm(384),
                nn.SiLU(inplace=True),
                nn.Linear(384, 192),
                nn.LayerNorm(192),
                nn.SiLU(inplace=True),
            )
            fusion_in_dim = 192 + 192

        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(inplace=True),
        )

        if self.use_gru:
            self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        else:
            self.gru = None

        # Head 1: card choice (0=wait, 1..4=hand slots 0..3).
        self.card_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, NUM_CARD_CHOICES),
        )

        # Head 2: tactical 8x12 spatial zone head.
        if self.use_cnn:
            if self.use_film:
                self.film_gen = nn.Sequential(
                    nn.Linear(hidden_dim + card_emb_dim, 192),
                    nn.SiLU(inplace=True),
                    nn.Linear(192, self.spatial_c2 * 2),
                )
            else:
                self.film_gen = None
                self.ctx_to_spatial = nn.Linear(hidden_dim, self.spatial_c2)
            self.zone_decoder = nn.Sequential(
                nn.Conv2d(self.spatial_c2, 32, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, 32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 1, kernel_size=1),
            )
        else:
            self.film_gen = None
            self.zone_head = nn.Sequential(
                nn.Linear(hidden_dim + card_emb_dim, 192),
                nn.SiLU(inplace=True),
                nn.Linear(192, NUM_ZONES),
            )

        # Auxiliary heads (win probability + enemy elixir estimate) and PPO value critic.
        self.win_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.enemy_elixir_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )

        self._running_hidden: torch.Tensor | None = None
        self._init_parameters()

    def _init_parameters(self) -> None:
        """Initialize weights randomly from scratch with orthogonal/Kaiming init."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.05)

    def reset_hidden(self) -> None:
        """Clear internal recurrent hidden state between episodes."""
        self._running_hidden = None

    @staticmethod
    def _adapt_spatial(spatial: torch.Tensor) -> torch.Tensor:
        """Accept [B, 14, 16, 12] or [B, 56, 16, 12] (and 2/3-frame stacks) cleanly."""
        if spatial.ndim != 4:
            raise ValueError(f"Expected 4D spatial tensor [B, C, 16, 12], got {tuple(spatial.shape)}")
        channels = spatial.shape[1]
        if channels == STACKED_CHANNELS:
            return spatial
        if channels == SINGLE_FRAME_CHANNELS:
            return spatial.repeat(1, FRAME_STACK, 1, 1)
        if channels % SINGLE_FRAME_CHANNELS == 0 and 0 < channels < STACKED_CHANNELS:
            missing = (STACKED_CHANNELS - channels) // SINGLE_FRAME_CHANNELS
            oldest = spatial[:, :SINGLE_FRAME_CHANNELS, :, :].repeat(1, missing, 1, 1)
            return torch.cat([oldest, spatial], dim=1)
        raise ValueError(
            f"Unsupported spatial channel count {channels}; expected {SINGLE_FRAME_CHANNELS} or {STACKED_CHANNELS}"
        )

    def _encode_cards(self, global_vector: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed hand cards, next card, and action-slot conditioning tokens."""
        bsz = global_vector.shape[0]
        device = global_vector.device

        raw_hand = torch.round(global_vector[:, 4:8]).to(torch.long)
        valid_hand = (raw_hand >= 0) & (raw_hand < NUM_DECK_CARDS)
        hand_tokens = torch.where(valid_hand, raw_hand.clamp(0, NUM_DECK_CARDS - 1), torch.full_like(raw_hand, EMPTY_CARD_TOKEN))

        raw_next = torch.round(global_vector[:, 12]).to(torch.long)
        valid_next = (raw_next >= 0) & (raw_next < NUM_DECK_CARDS)
        next_token = torch.where(valid_next, raw_next.clamp(0, NUM_DECK_CARDS - 1), torch.full_like(raw_next, EMPTY_CARD_TOKEN))

        hand_embs = self.card_embedding(hand_tokens)  # [B, 4, D]
        next_emb = self.card_embedding(next_token)  # [B, D]

        wait_idx = torch.full((bsz, 1), WAIT_CARD_TOKEN, dtype=torch.long, device=device)
        wait_emb = self.card_embedding(wait_idx)  # [B, 1, D]
        slot_pos = self.slot_embedding(torch.arange(NUM_CARD_CHOICES, device=device)).unsqueeze(0)  # [1, 5, D]
        slot_embs = torch.cat([wait_emb, hand_embs], dim=1) + slot_pos  # [B, 5, D]
        return hand_embs, next_emb, slot_embs

    def encode(
        self,
        spatial: torch.Tensor,
        global_vector: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Run shared encoder backbone and return intermediate representations."""
        sp = self._adapt_spatial(spatial)
        bsz = sp.shape[0]

        hand_embs, next_emb, slot_embs = self._encode_cards(global_vector)
        g_in = torch.cat(
            [global_vector, hand_embs.reshape(bsz, -1), next_emb],
            dim=1,
        )
        g_feat = self.global_mlp(g_in)

        if self.use_cnn:
            x = self.stem(sp)
            x = self.res1(x)
            spatial_map = self.res2(x)  # [B, C, 8, 12]
            avg_pool = spatial_map.mean(dim=(2, 3))
            max_pool = spatial_map.amax(dim=(2, 3))
            sp_feat = self.spatial_pool_proj(torch.cat([avg_pool, max_pool], dim=1))
        else:
            spatial_map = None
            pooled = self.mlp_pool(sp).reshape(bsz, -1)
            sp_feat = self.spatial_mlp(pooled)

        fused = self.fusion(torch.cat([sp_feat, g_feat], dim=1))
        if self.gru is not None:
            if hidden is None:
                h_prev = fused.new_zeros((bsz, self.hidden_dim))
            else:
                h_prev = hidden
            next_hidden = self.gru(fused, h_prev)
            ctx = fused + next_hidden
        else:
            next_hidden = None
            ctx = fused

        card_logits = self.card_head(ctx)
        return {
            "ctx": ctx,
            "spatial_map": spatial_map,
            "slot_embs": slot_embs,
            "card_logits": card_logits,
            "hidden": next_hidden,
        }

    def decode_zone_logits(
        self,
        encoded: Mapping[str, torch.Tensor | None],
        card_choice: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute [B, 96] zone logits conditioned on card_choice (or soft card mixture)."""
        ctx = encoded["ctx"]
        slot_embs = encoded["slot_embs"]
        card_logits = encoded["card_logits"]
        spatial_map = encoded["spatial_map"]
        assert ctx is not None and slot_embs is not None and card_logits is not None

        bsz = ctx.shape[0]
        if card_choice is not None:
            idx = card_choice.to(torch.long).clamp(0, NUM_CARD_CHOICES - 1)
            batch_idx = torch.arange(bsz, device=ctx.device)
            cond = slot_embs[batch_idx, idx]  # [B, D]
        else:
            probs = F.softmax(card_logits, dim=-1)
            cond = torch.einsum("bs,bsd->bd", probs, slot_embs)

        if self.use_cnn:
            assert spatial_map is not None
            if self.film_gen is not None:
                gamma_beta = self.film_gen(torch.cat([ctx, cond], dim=1))
                gamma, beta = gamma_beta.chunk(2, dim=1)
                modulated = spatial_map * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
            else:
                bias = self.ctx_to_spatial(ctx)[:, :, None, None]
                modulated = spatial_map + bias
            zone_map = self.zone_decoder(modulated)  # [B, 1, 8, 12]
            return zone_map.reshape(bsz, NUM_ZONES)

        return self.zone_head(torch.cat([ctx, cond], dim=1))

    def forward(
        self,
        spatial: torch.Tensor,
        global_vector: torch.Tensor,
        card_choice: torch.Tensor | None = None,
        hidden: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass conforming to contracts/state_schema.json and audit/verify_submission.py."""
        encoded = self.encode(spatial, global_vector, hidden=hidden)
        ctx = encoded["ctx"]
        card_logits = encoded["card_logits"]
        assert ctx is not None and card_logits is not None

        zone_logits = self.decode_zone_logits(encoded, card_choice=card_choice)
        win_logit = self.win_head(ctx)
        enemy_elixir = 10.0 * torch.sigmoid(self.enemy_elixir_head(ctx))
        value = self.value_head(ctx)

        out: dict[str, torch.Tensor] = {
            "card_logits": card_logits,
            "zone_logits": zone_logits,
            "win_logit": win_logit,
            "enemy_elixir": enemy_elixir,
            "value": value,
        }
        if encoded["hidden"] is not None:
            out["hidden"] = encoded["hidden"]
        return out

    @torch.inference_mode()
    def select_action(
        self,
        obs: Mapping[str, Any],
        deterministic: bool = False,
        hidden: torch.Tensor | None = None,
        use_internal_hidden: bool = False,
    ) -> dict[str, Any]:
        """Select a legal canonical action and telemetry dict from an observation."""
        t0 = time.perf_counter()
        device = next(self.parameters()).device

        raw_spatial = obs["spatial_grid"] if "spatial_grid" in obs else obs["spatial"]
        raw_global = obs["global_vector"] if "global_vector" in obs else obs["glob"]

        spatial = torch.as_tensor(raw_spatial, dtype=torch.float32, device=device)
        if spatial.ndim == 3:
            spatial = spatial.unsqueeze(0)
        global_vec = torch.as_tensor(raw_global, dtype=torch.float32, device=device)
        if global_vec.ndim == 1:
            global_vec = global_vec.unsqueeze(0)

        if "legal_card_mask" in obs:
            card_mask = torch.as_tensor(obs["legal_card_mask"], dtype=torch.bool, device=device)
        elif "card_mask" in obs:
            card_mask = torch.as_tensor(obs["card_mask"], dtype=torch.bool, device=device)
        else:
            card_mask = infer_legal_card_mask(global_vec).squeeze(0)
        if card_mask.ndim == 1:
            card_mask = card_mask.unsqueeze(0)

        if "legal_tile_mask" in obs:
            tile_mask = torch.as_tensor(obs["legal_tile_mask"], dtype=torch.bool, device=device)
        elif "tile_mask" in obs:
            tile_mask = torch.as_tensor(obs["tile_mask"], dtype=torch.bool, device=device)
        else:
            tile_mask = infer_legal_tile_mask(spatial).squeeze(0)
        if tile_mask.ndim == 2:
            tile_mask = tile_mask.unsqueeze(0)

        h_in = self._running_hidden if (use_internal_hidden and hidden is None) else hidden
        encoded = self.encode(spatial, global_vec, hidden=h_in)
        if use_internal_hidden and encoded["hidden"] is not None:
            self._running_hidden = encoded["hidden"].detach()

        ctx = encoded["ctx"]
        raw_card_logits = encoded["card_logits"]
        assert ctx is not None and raw_card_logits is not None

        dummy_zone = raw_card_logits.new_zeros((1, NUM_ZONES))
        masked_card_logits, _ = apply_legal_masks(
            raw_card_logits,
            dummy_zone,
            legal_card_mask=card_mask,
        )
        card_probs = F.softmax(masked_card_logits, dim=-1).squeeze(0)  # [5]

        if deterministic:
            chosen_slot = int(torch.argmax(masked_card_logits, dim=-1).item())
        else:
            chosen_slot = int(torch.multinomial(card_probs, num_samples=1).item())

        hand_ids = [int(round(float(v))) for v in global_vec[0, 4:8].tolist()]
        slot_is_spell = [False] + [is_card_spell(cid) if cid >= 0 else False for cid in hand_ids]

        # Compute masked zone distributions for legal hand slots to build top3_plays + chosen zone.
        zone_probs_by_slot: dict[int, torch.Tensor] = {}
        top_candidates: list[tuple[float, str, int, int]] = []
        legal_bits = card_mask[0].tolist()

        for slot_i in range(1, NUM_CARD_CHOICES):
            if not legal_bits[slot_i]:
                continue
            cid = hand_ids[slot_i - 1]
            cname = card_name_from_id(cid)
            if cname is None:
                continue
            slot_tensor = torch.tensor([slot_i], dtype=torch.long, device=device)
            z_raw = self.decode_zone_logits(encoded, card_choice=slot_tensor)
            _, z_masked = apply_legal_masks(
                masked_card_logits,
                z_raw,
                legal_tile_mask=tile_mask,
                is_spell_mask=slot_is_spell[slot_i],
            )
            z_probs = F.softmax(z_masked, dim=-1).squeeze(0)  # [96]
            zone_probs_by_slot[slot_i] = z_probs

            best_z = int(torch.argmax(z_probs).item())
            joint_p = float(card_probs[slot_i].item() * z_probs[best_z].item())
            top_candidates.append((joint_p, cname, best_z // TACTICAL_COLS, best_z % TACTICAL_COLS))

        if chosen_slot > 0 and chosen_slot in zone_probs_by_slot:
            chosen_z_probs = zone_probs_by_slot[chosen_slot]
            if deterministic:
                zone_idx = int(torch.argmax(chosen_z_probs).item())
            else:
                zone_idx = int(torch.multinomial(chosen_z_probs, num_samples=1).item())
            action_zone_xy = [zone_idx // TACTICAL_COLS, zone_idx % TACTICAL_COLS]
            heatmap_tensor = chosen_z_probs.reshape(TACTICAL_ROWS, TACTICAL_COLS)
        else:
            if chosen_slot > 0:
                # Legal slot with unknown card id; still decode safely.
                slot_tensor = torch.tensor([chosen_slot], dtype=torch.long, device=device)
                z_raw = self.decode_zone_logits(encoded, card_choice=slot_tensor)
                _, z_masked = apply_legal_masks(
                    masked_card_logits,
                    z_raw,
                    legal_tile_mask=tile_mask,
                    is_spell_mask=slot_is_spell[chosen_slot],
                )
                z_probs = F.softmax(z_masked, dim=-1).squeeze(0)
                zone_idx = int(torch.argmax(z_probs).item()) if deterministic else int(torch.multinomial(z_probs, 1).item())
                action_zone_xy = [zone_idx // TACTICAL_COLS, zone_idx % TACTICAL_COLS]
                heatmap_tensor = z_probs.reshape(TACTICAL_ROWS, TACTICAL_COLS)
            else:
                action_zone_xy = [0, 0]
                if zone_probs_by_slot:
                    best_playable_slot = max(zone_probs_by_slot, key=lambda s: float(card_probs[s].item()))
                    heatmap_tensor = zone_probs_by_slot[best_playable_slot].reshape(TACTICAL_ROWS, TACTICAL_COLS)
                else:
                    heatmap_tensor = torch.zeros((TACTICAL_ROWS, TACTICAL_COLS), dtype=torch.float32, device=device)

        heatmap_clamped = heatmap_tensor.clamp(0.0, 1.0)
        top_candidates.sort(key=lambda item: item[0], reverse=True)
        top3_plays = [
            {"card": cname, "zone": [int(r), int(c)], "prob": float(min(1.0, max(0.0, prob)))}
            for prob, cname, r, c in top_candidates[:3]
        ]

        win_prob = float(torch.sigmoid(self.win_head(ctx)).item())
        est_enemy_elixir = float((10.0 * torch.sigmoid(self.enemy_elixir_head(ctx))).item())
        inference_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "action_card_slot": int(chosen_slot),
            "action_zone_xy": action_zone_xy,
            "heatmap_8x12": heatmap_clamped.cpu().tolist(),
            "top3_plays": top3_plays,
            "win_prob": min(1.0, max(0.0, win_prob)),
            "est_enemy_elixir": min(10.0, max(0.0, est_enemy_elixir)),
            "inference_ms": float(inference_ms),
        }


def build_model(variant: str = "final") -> nn.Module:
    """Build a blank-weight ClashRoyaleNet for the requested architecture variant."""
    return ClashRoyaleNet(variant=variant)


def select_action(
    model: ClashRoyaleNet,
    obs: Mapping[str, Any],
    deterministic: bool = False,
    hidden: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Module-level wrapper calling model.select_action(obs, deterministic=...)."""
    return model.select_action(obs, deterministic=deterministic, hidden=hidden)
