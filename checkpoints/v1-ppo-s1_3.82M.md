# v1-ppo-s1 (PPO stage 1 from blank weights): 500k-step snapshot

**Status: mid-run snapshot, not the finished model.** The run continues to 2M steps; this file is replaced when a later snapshot evaluates better.

- Weights: random init -> PPO in the simulator (`ml/train_ppo.py`, `ml/configs/ppo.yaml`, seed 0), 501,760 env steps (update 490 of 1,953).
- Opponents in training: passive x4, random x2, bridge spam x2 envs. Scripted bots are opponents only; the reward is match outcome plus tower damage traded.
- Interface: TorchScript dict, enemy elixir 0..10 (CONTRACT_MODEL.md). 3,822,567 parameters.

## Evaluation

32 matches per opponent (8 envs x 4), argmax actions as `serve/policy_server.py` plays them, eval seeds disjoint from training.

| Opponent | Blank weights | This snapshot | Troop channels blanked |
|---|---|---|---|
| passive | 0/32 | 12/32 (38%) | 12/32 (38%) |
| random | 4/32 | 22/32 (69%) | 21/32 (66%) |
| bridge spam | 5/32 | 16/32 (50%) | 16/32 (50%) |
| heavy beatdown | 4/32 | 10/32 (31%) | 10/32 (31%) |

"Troop channels blanked" zeroes spatial channels 0-11, which is what the phone extractor sends until troop detection lands.
