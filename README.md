# CrownZero

**Team Olympus** · Clash of Commits (MLH) · PS-AI-02

A compact deep learning agent, built from blank weights, that plays Clash Royale on a real Android phone in real time.

| | |
|---|---|
| Model | SpatialPolicyNet: CNN + GRU, **3,822,567 parameters** (cap: 10M) |
| Inference | Laptop CPU, TorchScript, 2 decisions per second |
| Pretrained gameplay weights | None. Weights start random. |
| External AI APIs | None, at training or inference time |
| Hand-coded strategy | None. Only legality masking (elixir and placement rules). |

## How it works

```mermaid
flowchart LR
    P[Android phone<br/>Training Camp] -- "USB: screenrecord H.264" --> C[vision/phone_capture.py]
    C --> E[vision/state_extractor.py<br/>frame to state]
    S[sim/env_wrapper.py<br/>RoyaleSim, Gymnasium] -.-> O
    E --> O[serve/orchestrator.py<br/>2 Hz loop]
    O -- "state, ws :8765" --> M[serve/policy_server.py<br/>SpatialPolicyNet]
    M -- "action, ws :8766" --> O
    O --> X[vision/adb_executor.py<br/>legal check, then tap]
    X -- adb input tap --> P
    L[serve/league_orchestrator.py<br/>or serve/mock_publisher.py] -- "envelope, ws :8765" --> D[ui/dashboard<br/>heatmap, win probability]
    W[serve/watchdogs.py] -. restarts .-> O & M
```

1. **See.** The phone screen streams over USB. The extractor reads the hand, the next card, elixir, the match timer and tower health. It turns them into the shared state: a `[14, 16, 12]` arena grid and a `[20]` global vector. Any value it cannot read reliably is listed as uncertain, never guessed.
2. **Decide.** Twice a second, the policy picks one of 5 card choices (wait, or hand slot 1 to 4) and one of 96 arena zones (8 × 12). It also estimates the win probability and the enemy's elixir. Illegal moves are masked out before sampling.
3. **Act.** The executor takes a fresh screenshot, checks the move is still legal, and taps the card and then the zone.
4. **Show.** The dashboard (fed today by the league orchestrator, not this loop) draws the board, the policy's placement heatmap, the win probability and the top three plays it considered.

The same loop runs on the phone or on the simulator. One flag switches between them. The dashboard is fed today by the league orchestrator (`serve/league_orchestrator.py`), not by this loop, so its toolbar switches the league orchestrator's source.

### Contract

Every message between processes follows `contracts/state_schema.json` (v1.1.0) and is checked by `contracts/validators.py`. A malformed message raises an error; it is never silently fixed.

- **State:** `spatial_grid [14,16,12]`, the last 4 frames stacked to 56 channels for the model, plus `global_vector [20]`.
- **Action:** `action_card_slot` 0 to 4 (0 = wait) and `action_zone_xy = [row 0-7, col 0-11]`, with row 0 at the enemy end. Troops may go only on our half of the arena, rows 4 to 7. Spells may go anywhere.
- **Deck:** Knight, Archers, Giant, Musketeer, Valkyrie, Minions, Fireball, Arrows.

## Training

- **Imitation learning.** Matches we recorded in Training Camp become `(state, action)` labels. The card comes from the hand and elixir changes (`data/state_action_inferrer.py`). The zone comes from the finger-tap log recorded with each match (`vision/tap_logger.py`).
- **Reinforcement learning.** `sim/env_wrapper.py` wraps the open-source [RoyaleSim](https://pypi.org/project/royalesim/) engine as a Gymnasium environment, with the same state and action as the phone. The opponents are scripted bots: random, passive, bridge spam and heavy beatdown, in `sim/scripted_opponents.py`. Scripted bots are used only as opponents and never inside the agent. Domain randomisation adds troop dropout, tile jitter and tap delay, so the policy does not overfit to the simulator.

## Measured results

All measurements below are our own, on an RTX 5050 laptop with a 16-core CPU. Inference runs on the CPU.

| What | Result |
|---|---|
| Real card play on a phone (Training Camp) | Valkyrie played to zone [5, 5]; it landed within about 1 tile and elixir dropped from 10 to 6 |
| State extraction on a live match | 124 of 124 states passed the contract checks (61 s recording) |
| Deck recognition | All 8 cards read correctly from a live hand |
| Simulator speed | 14,000 to 20,000 steps/s with 64 environments; about 3,500 with one |
| SpatialPolicyNet forward pass | p95 2.3 to 2.6 ms, laptop under heavy load, 4 threads |
| State to action, full processes | p95 4.0 ms (max 38 ms) |
| Policy server killed | Actions back in 1.0 to 1.5 s |
| USB cable pulled mid-match | Back 1.0 s after it is plugged in again |
| Phone ↔ simulator switch | Median 1.43 s to the phone, 0.56 s to the simulator |
| 10 back-to-back matches (stress test, recorded frames) | No crash; memory, open files and threads stayed flat |
| Test suite | 278 passed; 3 more run only with our phone recordings |

### Status

- **Done:** the full loop (phone capture, state extraction, policy server, tap executor, dashboard, watchdogs), the simulator environment, the scripted opponents, the data labelling and the model.
- **In progress:** training the policy, and reading troop types from the phone. The live state does not yet carry troop positions, so the troop channels of the grid are empty on the phone. The simulator fills them.
- The dashboard's *Proof of Learning* panel shows real logged curves from the league stack's full ablation run below (200k to 500k PPO steps per ablation). All of it is in the simulator against scripted bots, not on a phone.

## League training pipeline (Slices 0 to 6)

A second, self-contained training stack trains `ClashRoyaleNet` (ResNet CNN + residual GRU + FiLM card-conditioned zone head, 888,521 parameters) with behavioural cloning and then curriculum PPO with league self-play. It lives next to the live loop under its own module names, so the two stacks do not clash. Like the live loop, it loads `contracts/state_schema.json` v1.1.0; `stable_release/v4-frozen/state_schema.json` (v1.0.0) is only the frozen checkpoint's record.

| Module | Contents |
|---|---|
| `ml/league_model.py` | `ClashRoyaleNet` and its three ablation variants (`sparse_mlp`, `spatial_cnn`, `final`) |
| `ml/train_bc_league.py`, `ml/train_ppo_league.py`, `ml/finetune_live.py` | BC warm-start, 3-stage curriculum PPO + league, sim-to-real calibration |
| `ml/configs/` | BC, reward sweep and the four tracked ablation configs |
| `sim/league_env.py` | `ClashRoyaleEnv` / `VectorizedClashEnv`, a pure-Python 2 Hz simulator |
| `sim/league_opponents.py`, `sim/league_domain_rand.py` | Its scripted opponents and domain randomisation |
| `serve/league_policy_server.py`, `serve/league_orchestrator.py`, `serve/league_watchdogs.py`, `serve/mock_publisher.py` | A serving loop for `ClashRoyaleNet` checkpoints |
| `contracts/frame_validators.py` | The `Validators` class this stack checks messages with |
| `data/augment.py` | 2× left-right mirror augmentation and `class_weights.json` |
| `scripts/` | `run_all_ablations.py`, `freeze_release.py`, `stress_test_10_matches.py` |
| `stable_release/v4-frozen/` | Checkpoint from the fast run, with its config, schema and SHA-256 manifest. A quick test run (256 logged steps per ablation), not a trained policy |
| `stable_release/v3-beast/` | Best checkpoint of ablation 4 from the full run (step 307,200 of 501,760, not the final step), with its config, schema and SHA-256 manifest |

```bash
python scripts/run_all_ablations.py --fast --force-freeze     # ~2 min CPU: baselines, BC, 4 ablations, dashboard export, freeze, audit
python scripts/stress_test_10_matches.py --checkpoint stable_release/v4-frozen/model.pt --matches 10
python -m serve.league_orchestrator --source local_sim --checkpoint stable_release/v4-frozen/model.pt
```

`audit/BENCHMARK_REPORT.md` and `audit/logs/` hold the results of the full run (`--full`).

### Full ablation run (Dec 4)

On CPU, 1 seed per run (base seed 42, +17 per ablation).

| Run | PPO steps | Win rate | Mean return | Games per eval |
| --- | --- | --- | --- | --- |
| Random baseline | - | 20.0% | -8.52 | 20 |
| Scripted baseline | - | 45.0% | -1.03 | 20 |
| Ablation 1: Sparse MLP | 200,704 | 41.7% | -3.12 | 12 |
| Ablation 2: Masked CNN | 250,880 | 25.0% | -4.81 | 12 |
| Ablation 3: Domain randomisation (BC init) | 300,032 | 16.7% | -7.64 | 12 |
| Ablation 4: League final (BC init) | 501,760 | 27.8% | -4.64 | 18 |
| Best checkpoint of ablation 4 (`v3-beast`, step 307,200) | - | 62.5% | 3.33 | 24 |

`v3-beast` is ablation 4's best checkpoint, saved at step 307,200 when it won 77.8% of an 18-game training eval. It is not the final step: at step 501,760 the same run won 27.8%. On a fresh 24-game test it won 62.5%. Those 24 games rotate through the 4 scripted bots, 6 games each, with domain randomisation in half of them. By bot it won: random 6, heavy beatdown 5, bridge spam 2.5, passive 1.5 (a draw counts as half). So it beats weak play but wins only about 1 in 3 against the two stronger bots. With 12 to 24 games and 1 seed, gaps under about 15 points are noise. So 62.5% against the scripted baseline's 45% is within noise and does not show that `v3-beast` plays better than the scripted bot.

Reward ablation, same day (250,880 steps each, 12 games per eval, 1 seed): `ablation_reward_balanced.yaml` ended at 37.5% win and -3.71 mean return, against 25.0% and -8.14 for `ablation_reward_defense.yaml`. Balanced is the recommended reward setting, but with 12 games and 1 seed the gap is noisy. The per-update logs are in `audit/logs/reward_ablation/`.

`STATUS.md` tracks each slice, and `docs/STAGE_PITCH_AND_QA.md` has the stage script.

## Quick start

Requires Python 3.12. Live play also needs `adb`, `ffmpeg` and an Android phone with USB debugging on. The dashboard needs Node.js.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt --index-strategy unsafe-best-match
.venv/bin/python -m pytest -q                 # all tests; a few skip without our phone recordings
.venv/bin/python export/count_params.py       # parameter budget check: exits 1 at or above the cap
```

Export a model with blank weights, so the loop can run before training. The watchdog and `serve.policy_server` read `stable_release/policy.pt` by default. `ServedPolicy` returns the dict the server reads, with enemy elixir in elixir units (0 to 10):

```bash
.venv/bin/python -c "import torch; from export.export_ts import ServedPolicy; from ml.model import build_model, load_config
m = ServedPolicy(build_model(load_config(), seed=0)).eval()
torch.jit.script(m).save('stable_release/policy.pt')"
```

Run the loop against the simulator, each command in its own terminal:

```bash
.venv/bin/python -m serve.orchestrator --source local_sim
.venv/bin/python -m serve.policy_server
```

This loop does not feed the dashboard yet (it sends no `policy_to_executor_and_ui` envelope). To watch the dashboard, run the league orchestrator or `serve.mock_publisher` instead:

```bash
.venv/bin/python -m serve.league_orchestrator --source local_sim --checkpoint stable_release/v4-frozen/model.pt
cd ui/dashboard && npm install && npm run dev
```

Run it on the phone: open Clash Royale in **Training Camp**, then:

```bash
.venv/bin/python -m serve.orchestrator --source usb_phone          # dry run: prints the taps it would make
.venv/bin/python -m serve.orchestrator --source usb_phone --live   # taps the phone for real
.venv/bin/python -m serve.orchestrator --switch local_sim          # switch a running loop to the simulator
```

`python -m serve.watchdogs` runs the policy server and the orchestrator as separate processes and restarts either one within 2 s if it dies.

Record a match for training (states, frames and finger taps):

```bash
.venv/bin/python vision/state_extractor.py live data/dataset_store/my_match
.venv/bin/python -m data.state_action_inferrer data/dataset_store/my_match/states.jsonl \
    --taps data/dataset_store/my_match/taps.jsonl --out labels.jsonl
```

### Model training and export

```bash
# PPO stage 1 from blank weights in the simulator (scripted bots as opponents only). Reproduces checkpoints/v1-ppo-s1_*:
.venv/bin/python ml/train_ppo.py --config ml/configs/ppo.yaml --export-dir checkpoints --export-tag v1-ppo-s1
.venv/bin/python ml/train_ppo.py --config ml/configs/ppo.yaml --resume runs/<run>/last.pt   # continue a run
.venv/bin/python ml/train_bc.py --config ml/configs/bc.yaml --max-minutes 2      # blank-weight BC smoke test on synthetic data -> runs/
.venv/bin/python export/export_ts.py --ckpt runs/<run>/best.pt --tag bc-<run>   # export trained weights -> checkpoints/
```

`train_ppo.py` writes `runs/<run>/` (config, `metrics.csv`, `last.pt` to resume) and exports three files: `<tag>_<params>M.pt` (TorchScript, for the policy server), its `.json` sidecar (training settings and win rates against each scripted bot, next to a blank-weight baseline), and `<tag>_<params>M_state_dict.pt` (for `audit/verify_submission.py --checkpoint`).

- `CONTRACT_MODEL.md`: how to load and call an exported `.pt` (the interface `serve/policy_server.py` loads).
- `DATA_FORMAT.md`: the per-match `.npz` layout for real behavioural-cloning data. Switch from synthetic to real data with `synthetic: false` and `data_dir` in `ml/configs/bc.yaml`.

## Repository layout

| Path | Contents |
|---|---|
| `contracts/` | The state and action schema (frozen), validators and a mock state publisher |
| `vision/` | Phone capture, frame to state extraction, the tap executor, the tap logger, unit badge detection |
| `sim/` | Gymnasium wrapper over RoyaleSim, scripted opponents, domain randomisation |
| `ml/` | SpatialPolicyNet, the legal-action masks, behavioural-cloning data and training |
| `serve/` | Policy server, 2 Hz orchestrator, process watchdogs |
| `data/` | Action labelling from states and taps, and the tap detector for clean frames |
| `ui/dashboard/` | Live battle dashboard (React, Vite) |
| `export/` | TorchScript export and the parameter budget check |
| `checkpoints/` | Exported TorchScript models, each with a JSON sidecar |
| `audit/` | Submission checker: parameter cap, banned imports and APIs, CPU latency, a short training run |
| `ml/configs/` | `base.yaml`: model shapes, seeds and the parameter budget; `bc.yaml`: training |
| `AGENT_MASTER_SPEC.md` | The rules every contributor and coding agent follows |

## Rules we hold ourselves to

- Weights are initialised randomly inside the hackathon. No pretrained gameplay policy is ever loaded.
- No LLM or hosted AI endpoint is called. `tests/test_no_forbidden.py` and `audit/verify_submission.py` check the code for this.
- No gameplay rules in the agent. The only hand-written logic is the legality mask in `ml/masks.py`.
- On the phone the agent plays only Training Camp. It never enters ranked, never spends gems or gold and never changes the deck.

## Team Olympus

| | Focus |
|---|---|
| [@muffedd](https://github.com/muffedd) | Lead, dashboard, audit |
| [@Barathkumar-17](https://github.com/Barathkumar-17) | Contracts, validators, watchdogs, action labelling |
| [@bowsii](https://github.com/bowsii) | Model and training |
| [@Hexraei](https://github.com/Hexraei) | Phone vision, simulator, serving loop |
| [@SriyazhiniS](https://github.com/SriyazhiniS) | Match data and benchmarks |

Clash Royale is a trademark of Supercell. This is an unofficial research project with no affiliation to Supercell.
