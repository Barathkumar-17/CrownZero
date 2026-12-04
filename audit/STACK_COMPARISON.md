# Stack comparison: SpatialPolicyNet (A) vs ClashRoyaleNet (B)

Status: investigation notes (results section is filled in below when the benchmark finishes).

## What exists in the repo

| | Stack A: SpatialPolicyNet | Stack B: ClashRoyaleNet |
|---|---|---|
| Code | `ml/model.py`, served by `serve/policy_server.py` (loads a TorchScript file) | `ml/league_model.py`, trained in `sim/league_env.py` (`ml/train_ppo_league.py`, `ml/train_bc.py`), served by `serve/league_policy_server.py` |
| Parameters (measured) | 3,822,567 | 888,521 |
| Trained checkpoint in the repo | **None.** `git log --all` shows only one weights file ever committed: `stable_release/v4-frozen/model.pt`. `runs/`, `export/` and `data/` hold no weights (`runs/` is git-ignored). Remote branches `slice1/spatial-policy-net` and `slice1/spatial-policy-net-dev` were fetched: no `.pt/.pth/.ts/.onnx` file in either. (The clone is shallow, so older history that was never fetched is not checked.) | `stable_release/v4-frozen/model.pt` (manifest: 888,521 params, sha256 d1bbcd73..., source `runs/ablation_suite/ablation_4_league_final/best.pt`, which is not in the repo) |
| Simulator | `sim/env_wrapper.py` (`royalesim` engine) | `sim/league_env.py` (own 2 Hz Python env) |
| Bots | `sim/scripted_opponents.py` | `sim/league_opponents.py` (same four bots, same code in both files) |

## Can they share a simulator?

Yes. Both nets take the same input: `spatial [1,56,16,12]` (4 frames x 14 channels) and `global [1,20]`, both from `contracts/state_schema.json`. Both output card logits [5], zone logits over 96 tiles, a win logit and an enemy-elixir estimate. Both sims emit the same observation dict. No input adapter is needed. The only difference is the output format (A returns a tuple, B a dict). A one-line wrapper that turns A's tuple into a dict is the only glue, and the benchmark uses it only for the untrained control below.

## The blocking problem

Stack A has no trained weights anywhere reachable. README says it "ships", but there is nothing to run. So a trained-A vs trained-B comparison is **not possible**. To make one, someone must train SpatialPolicyNet (no training script targets it except `ml/train_bc.py`, which imports from `ml/league_model.py`, so a new training loop or a model switch would be needed) or find the weights file the team may hold outside git.

What was done instead: Stack B (trained) is benchmarked against baselines. Untrained (random-weights) versions of both nets are included as controls, so we can see whether training moved B above what an unlearned net scores. The untrained A row says nothing about how good A could become.
