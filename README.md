# clash-royale-dl-model

## SpatialPolicyNet (Slice 1)

Blank-weight CNN + GRU policy for a from-scratch Clash Royale agent. CPU-only, no pretrained weights, no external AI APIs.

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt --index-strategy unsafe-best-match
.venv/bin/python -m pytest -q
.venv/bin/python export/count_params.py
```

- `ml/configs/base.yaml`: every shape, seed and param limit.
- `ml/model.py`: `SpatialPolicyNet`. `forward(spatial[B,56,16,12], global_vec[B,20])` returns
  `(card_logits[B,5], zone_logits[B,5,96], win_logit[B,1], enemy_elixir[B,1])`. Card index 0 = wait, 1..4 = hand slots (per `contracts/state_schema.json`).
  `forward_core(..., h)` carries the GRU state.
- `ml/masks.py`: the legal-action mask, the only hardcoded game logic.
- `export/count_params.py`: param budget check. Exits 1 if the total is at or above the cap.

## ML (Bausic)

Behavioral-cloning warm start, TorchScript export and the model contract. CPU only.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pytest -q                       # whole repo
.venv/bin/python export/count_params.py             # 3,822,567 params (cap 10M)
.venv/bin/python ml/train_bc.py --config ml/configs/bc.yaml --max-minutes 2   # blank-weight smoke test on synthetic data -> runs/
.venv/bin/python export/export_ts.py --tag v0-dummy --seed 0                 # -> checkpoints/<tag>_<params>M.pt + .json
.venv/bin/python export/export_ts.py --ckpt runs/<run>/best.pt --tag bc-<run>  # export trained weights
```

- Configs live in `ml/configs/` (`base.yaml` model shapes, `bc.yaml` training).
- `CONTRACT_MODEL.md`: how to load and call the exported `.pt`. `DATA_FORMAT.md`: the per-match `.npz` layout for real BC data.
