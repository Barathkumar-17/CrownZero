# Model contract for the policy server

Applies to every TorchScript file in `checkpoints/` (e.g. `checkpoints/v0-dummy_3.82M.pt`).
The `.json` file next to each `.pt` records its param count, torch version, export method, seed and git commit.

## Load

```python
import torch
policy = torch.jit.load("checkpoints/v0-dummy_3.82M.pt", map_location="cpu")
policy.eval()
```

Needs torch 2.15.0+cpu (see `requirements.txt`). `torch.jit.load` prints a deprecation `FutureWarning` in this version. It is harmless.

## Signature

```python
card_logits, zone_logits, win_logit, enemy_elixir = policy(spatial, global_vec)
```

| | name | shape | dtype |
|---|---|---|---|
| in | `spatial` | `[B, 56, 16, 12]` | float32 |
| in | `global_vec` | `[B, 20]` | float32 |
| out 0 | `card_logits` | `[B, 5]` | float32 |
| out 1 | `zone_logits` | `[B, 5, 96]` | float32 |
| out 2 | `win_logit` | `[B, 1]` | float32 (apply `sigmoid` for win probability) |
| out 3 | `enemy_elixir` | `[B, 1]` | float32 (same normalisation as `global_vec[0]`, elixir / 10) |

The outputs come back as a tuple, always in this order.

## Inputs

- `spatial`: 4 stacked frames × 14 channels = 56. **Oldest frame first**: channels 0..13 are frame t-3, and 42..55 are the current frame t. Channel meaning per frame follows `contracts/state_schema.json` (`observation_spec.spatial_grid`).
- `global_vec`: the 20 fields of `observation_spec.global_vector`, for the current frame only.

## Card index convention

| index | meaning |
|---|---|
| 0 (`WAIT_INDEX`) | wait / no-op |
| 1, 2, 3, 4 | hand slots 0, 1, 2, 3 |

## Choosing an action (masks are the caller's job)

The model does **not** apply legality masks. The caller applies them with `ml/masks.py`, which fills illegal entries with **-1e9**:

```python
from ml.masks import WAIT_INDEX, apply_masks, build_card_mask

card_mask = build_card_mask(hand_present, card_costs, elixir)   # [B,5] bool, wait always legal
card_l, zone_l = apply_masks(card_logits, zone_logits, card_mask, zone_mask)  # zone_mask [B,96] or [B,5,96]
card = int(card_l[0].argmax())          # or sample from softmax
if card != WAIT_INDEX:
    zone = int(zone_l[0, card].argmax())  # zone row of the CHOSEN card, 0..95 on the 8x12 tactical grid
```

Pick the zone from `zone_logits[0, chosen_card]`. Each card has its own row of 96 zone logits. When the chosen card is wait, ignore the zone.

## Recurrent state

The GRU state **resets to zeros on every call** in this version (`forward` is stateless). Carrying state across calls needs `forward_core(spatial, global_vec, h)`. That method is not part of the exported contract yet.
