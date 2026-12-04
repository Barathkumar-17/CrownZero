# clash-royale-dl-model

Live battle page: `ui/dashboard`.

## SpatialPolicyNet (Slice 1)

Blank-weight CNN + GRU policy for a from-scratch Clash Royale agent. CPU-only, no pretrained weights, no external AI APIs.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt --index-strategy unsafe-best-match
.venv/bin/python -m pytest -q
.venv/bin/python export/count_params.py
```

- `configs/base.yaml`: every shape, seed and param limit.
- `ml/model.py`: `SpatialPolicyNet`. `forward(spatial[B,56,16,12], global_vec[B,20])` returns
  `(card_logits[B,5], zone_logits[B,5,96], win_logit[B,1], enemy_elixir[B,1])`. Card index 0 = wait, 1..4 = hand slots (per `contracts/state_schema.json`).
  `forward_core(..., h)` carries the GRU state.
- `ml/masks.py`: the legal-action mask, the only hardcoded game logic.
- `export/count_params.py`: param budget check. Exits 1 if the total is at or above the cap.
