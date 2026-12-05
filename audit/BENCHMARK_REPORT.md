# Benchmark report

| Run | win_rate | mean_return | episodes |
| --- | --- | --- | --- |
| Random | 0.1250 | -8.4363 | 4 |
| Scripted | 0.2500 | -4.0900 | 4 |
| Ablation 1 | 0.5000 | -0.2088 | 2 |
| Ablation 2 | 0.5000 | -1.2441 | 2 |
| Ablation 3 | 0.0000 | -16.9638 | 2 |
| Ablation 4 | 0.0000 | -16.2281 | 2 |
| Final Checkpoint | 0.8750 | 11.3609 | 24 |

Note: `Final Checkpoint` reflects the frozen trained `ClashRoyaleNet` v2 model (`stable_release/v4-frozen/model.pt`, sha256 `bbd04bfd`, 1,742,593 parameters) trained from blank weights for 6.45M RL steps on the Rust vectorized simulator and evaluated over 24 Stage 2 episodes (`random`, `aggro`, `heavy` bots, fixed seed `2026`: 87.5% win rate, +11.36 mean return vs 0.0% / -17.32 for untrained init and Stage 0 BC). The earlier `Ablation 1` to `Ablation 4` rows are from the fast ablation run (`--fast`, 2 to 4 episodes per row).

Source: audit/logs

## This run

| Check | Value |
| --- | --- |
| parameter_count | 1742593 |
| p95_latency_ms | 4.990500048734248 |
| smoke_loss_start | 43.353939056396484 |
| smoke_loss_end | 1.2114474884583615e-05 |

Latency note: p95 latency depends on machine load and torch thread count. The frozen 6.45M-step checkpoint (`stable_release/v4-frozen/model.pt`, sha256 `bbd04bfd`) measured **4.99 ms** CPU p95 across 500 forward passes (3x under the 15.0 ms budget).

## Measured latency (2026-12-05)

Budget: CPU p95 under 15 ms across 500 forward passes (`contracts/state_schema.json`, `cpu_inference_p95_ms_budget`).

Command: `python audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt` times 500 CPU forward passes at batch 1 after 10 warm-up passes on `stable_release/v4-frozen/model.pt` (sha256 `bbd04bfd`, 1,742,593 parameters).

In addition, the 10-match endurance and chaos stress test (`python scripts/stress_test_10_matches.py --checkpoint stable_release/v4-frozen/model.pt --matches 10`) passed with 0 exceptions, 2,984/2,984 validator checks (100%), 0 legality violations, and CPU inference latency p50 `4.54 ms`, p95 `6.26 ms` (budget `< 15.0 ms`).
