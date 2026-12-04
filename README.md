# Clash AI (PS-AI-02)

Clash AI is a from-scratch deep learning agent for Clash Royale. It initializes every policy weight randomly, runs locally on CPU under 15 ms p95 per decision at 2 Hz, and contains zero hardcoded gameplay rules, zero pretrained gameplay policies, and zero external AI API calls.

## Core constraints and design

All modules share one frozen contract in `contracts/state_schema.json` (version `1.0.0`), enforced at runtime by `contracts/validators.py`:

- **Observation state.** A `[14, 16, 12]` float32 spatial grid (6 ally unit archetype HP channels, 6 enemy unit archetype HP channels, tower HP map, and binary troop placement mask) stacked across 4 frames to `[56, 16, 12]`, paired with a `[20]` float32 `global_vector` holding elixir, clock, hand IDs, hand costs, next card, tower HP, and elapsed time since last play.
- **Factored action space.** Head 1 chooses among 5 slots (`0` for wait, `1` through `4` for hand slots `0` through `3`). Head 2 predicts a `[8, 12]` tactical placement zone (`96` zones) conditioned on the chosen card embedding via FiLM modulation.
- **Standard legality masking.** Illegal hand slots above current elixir and illegal enemy-side tiles for non-spell cards receive `-1e9` logit masks before softmax. The policy learns every tactical choice through behavioral cloning and reinforcement learning.
- **Auxiliary heads.** The network also predicts match win probability (binary cross-entropy loss) and hidden enemy elixir in the `0.0` to `10.0` range (mean squared error loss).
- **Model budget.** `ml/model.py` (`build_model()`) stays well below the 10,000,000 parameter ceiling and below the 15 ms CPU p95 forward budget over 500 passes.

## Repository layout

```text
clash-ai/
  contracts/
    state_schema.json          # Frozen observation, action, and WebSocket message contract
    validators.py              # Strict shape, range, and elixir legality validators
  sim/
    env_wrapper.py             # 2 Hz Gymnasium Clash Royale physics simulator and VectorizedClashEnv
    scripted_opponents.py      # RandomBot, PassiveBot, BridgeSpamBot, HeavyBeatdownBot
    domain_rand.py             # Troop dropout, tile jitter, elixir noise, 300-600 ms ADB lag wrapper
  vision/
    phone_capture.py           # USB Android scrcpy/ADB frame capture
    state_extractor.py         # Phone screenshot to canonical [14,16,12] and [20] tensors
    adb_executor.py            # Tactical zone [row, col] to calibrated ADB screen taps
  data/
    action_inferrer.py         # Three-signal tap detector for 2 FPS recorded matches
    augment.py                 # 2x left-right arena mirror augmentation and class_weights.json
  ml/
    model.py                   # ResNet CNN + GRU + FiLM factored heads + win/elixir aux heads
    train_bc.py                # Stage 0 behavioral cloning warm-start from blank weights
    train_ppo_league.py        # Stage 1-3 Curriculum PPO + Main vs 2 Exploiters league trainer
    finetune_live.py           # Slice 4 short sim-to-real calibration on live USB phone states
    configs/                   # YAML configs for BC and all 4 W&B ablation runs
  serve/
    policy_server.py           # Local CPU inference engine with 4-frame ring buffer
    orchestrator.py            # 2 Hz runtime loop with 1-click local_sim / usb_phone failover
    watchdogs.py               # Process supervisor (<2s restart) and 150 ms FrameFallback guard
  ui/
    dashboard/                 # React live battle heatmap, win-probability bar, and Proof of Learning charts
  scripts/
    run_all_ablations.py       # One-command baselines, BC warm-start, 4 ablations, export, freeze, audit
    freeze_release.py          # Immutable snapshot builder for stable_release/<tag>/
    stress_test_10_matches.py  # 10-match consecutive endurance and chaos contract verifier
  audit/
    verify_submission.py       # Parameter cap, AST heuristic scan, 500-pass p95 latency, 60s blank-weight smoke train, W&B table
```

## Setup

Install Python dependencies and PyTorch (CPU or CUDA wheel for your machine):

```bash
pip install -r requirements.txt
pip install torch
```

Install dashboard dependencies:

```bash
cd ui/dashboard
npm ci
```

## One-command reproducibility

### 1. Run all baselines, ablations, dashboard export, release freeze, and judge audit

Run the 2-minute local CPU verification pipeline:

```bash
python scripts/run_all_ablations.py --fast --force-freeze
```

Run the full cloud GPU training suite:

```bash
python scripts/run_all_ablations.py --full --force-freeze
```

This single command performs five steps in order:

1. Evaluates `Random` and `Scripted` (`BridgeSpamBot` and `PassiveBot`) inside `sim.env_wrapper.ClashRoyaleEnv` and writes `audit/logs/random.csv` and `audit/logs/scripted.csv`.
2. Generates a teacher warmup dataset, mirrors it 2x with `data.augment` to produce `class_weights.json`, and runs `ml/train_bc.py` warm-start from blank weights.
3. Trains `Ablation 1` (Sparse MLP), `Ablation 2` (Masked CNN), `Ablation 3` (Domain Rand), and `Ablation 4` (League Final) through `ml/train_ppo_league.py`, evaluates `Final Checkpoint`, and writes W&B-format CSV logs into `audit/logs/`.
4. Exports the real ablation trajectories to `ui/dashboard/public/learning/metrics.json` with `"is_real_run": true`, clearing the dashboard placeholder banner.
5. Freezes `stable_release/v4-frozen/` via `scripts/freeze_release.py` and runs `audit/verify_submission.py`.

### 2. Run the standalone submission audit

```bash
python audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt --logs audit/logs
```

The verifier checks the `<10,000,000` parameter cap, scans `ml/` and `serve/` ASTs for gameplay rules, pretrained gameplay weights, and external AI APIs, benchmarks CPU p95 over 500 forward passes against the 15 ms ceiling, runs a 60-second blank-weight training check to confirm loss decreases, and renders `audit/BENCHMARK_REPORT.md` from `audit/logs/`.

### 3. Run the 10-match endurance and chaos stress test

```bash
python scripts/stress_test_10_matches.py --checkpoint stable_release/v4-frozen/model.pt --matches 10
```

This script runs 10 consecutive full matches mixing `PassiveBot`, `BridgeSpamBot`, `HeavyBeatdownBot`, `RandomBot`, and `DomainRandomizationWrapper` noisy-vision matches. It verifies zero exceptions, 100% `Validators` pass rate on every state and action message, zero illegal actions, and CPU p95 latency under 15 ms, printing both a Markdown table and a JSON report.

### 4. Freeze an immutable release manually

```bash
python scripts/freeze_release.py \
  --tag v4-frozen \
  --checkpoint runs/ablation_suite/ablation_4_league_final/best.pt \
  --config ml/configs/ablation_4_league_final.yaml
```

The script copies `model.pt`, `config.yaml`, and `state_schema.json` into `stable_release/<tag>/` and writes `manifest.json` with the git SHA, checkpoint SHA-256 hash, UTC timestamp, and verified parameter count. It refuses to overwrite an existing tag unless `--force` is passed.

### 5. Run the live 2 Hz orchestrator and dashboard

Start the policy orchestrator on local simulator mode (broadcasts on `ws://127.0.0.1:8765`):

```bash
python -m serve.orchestrator --source local_sim --checkpoint stable_release/v4-frozen/model.pt
```

Switch to a connected USB Android phone (dry-run by default; add `--live-adb` to send screen taps):

```bash
python -m serve.orchestrator --source usb_phone --checkpoint stable_release/v4-frozen/model.pt --live-adb
```

Launch the React live battle dashboard in a second terminal:

```bash
cd ui/dashboard
npm run dev
```

Open `http://127.0.0.1:5173` to inspect the 8x12 tactical probability heatmap, top 3 plays, win-probability bar, enemy elixir estimate, latency sparkline, and the Proof of Learning curves tab.

### 6. Run automated tests

```bash
pytest
```
