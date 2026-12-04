"""Legal-action masking. This is the ONLY hardcoded game logic allowed.

Card index convention (contracts/state_schema.json action_spec):
    0 = wait / no-op (always legal), 1..4 = hand slots 0..3.
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

WAIT_INDEX: int = 0


def build_card_mask(hand_present: Tensor, card_costs: Tensor, elixir: Tensor) -> Tensor:
    """hand_present [B,4] bool, card_costs [B,4], elixir [B,1] (same units as costs).

    Returns card_mask [B,5] bool: [wait, slot0..slot3]; True = legal.
    """
    affordable = card_costs.to(elixir.dtype) <= elixir
    slots = hand_present.bool() & affordable
    wait = torch.ones(slots.shape[0], 1, dtype=torch.bool, device=slots.device)
    return torch.cat([wait, slots], dim=1)


def apply_masks(
    card_logits: Tensor, zone_logits: Tensor, card_mask: Tensor, zone_mask: Tensor
) -> Tuple[Tensor, Tensor]:
    """Set illegal logits to finfo(dtype).min (finite, so softmax never NaNs).

    card_logits [B,5], zone_logits [B,5,96], card_mask [B,5] bool,
    zone_mask [B,5,96] or [B,96] bool (the latter broadcast to every card).
    Wait is forced legal regardless of card_mask. If a card row has no legal
    zone, all its zones become equal (uniform), still NaN-free.
    """
    neg = torch.finfo(card_logits.dtype).min
    card_mask = card_mask.bool().clone()
    card_mask[:, WAIT_INDEX] = True
    if zone_mask.dim() == 2:
        zone_mask = zone_mask.unsqueeze(1).expand_as(zone_logits)
    masked_cards = card_logits.masked_fill(~card_mask, neg)
    masked_zones = zone_logits.masked_fill(~zone_mask.bool(), torch.finfo(zone_logits.dtype).min)
    return masked_cards, masked_zones
