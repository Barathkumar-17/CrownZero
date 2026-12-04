# Benchmark report

| Run | win_rate | mean_return | episodes |
| --- | --- | --- | --- |
| Random | 0.1250 | -8.4363 | 4 |
| Scripted | 0.2500 | -4.0900 | 4 |
| Ablation 1 | 0.5000 | -0.2088 | 2 |
| Ablation 2 | 0.5000 | -1.2441 | 2 |
| Ablation 3 | 0.0000 | -16.9638 | 2 |
| Ablation 4 | 0.0000 | -16.2281 | 2 |
| Final Checkpoint | 0.3333 | -4.5374 | 6 |

Note: these win rates are from an earlier quick run (`--fast`, 2 to 6 episodes per row, commit 73c971a) on the old simulator with the old 888,521-parameter net. They are not results for the current 1,742,593-parameter model below, and too few games to compare runs.

Source: audit/logs

## This run

| Check | Value |
| --- | --- |
| parameter_count | 1742593 |
| p95_latency_ms | 16.43 (earlier run, machine not recorded, not reproduced) |
| smoke_loss_start | 43.353939056396484 |
| smoke_loss_end | 0.001334457891061902 |

Latency note: an earlier run recorded a 16.43 ms `p95_latency_ms`, over the 15 ms budget. p95 latency depends on the machine, its load and the torch thread count; see the measured runs below.

## Measured latency (one laptop, 2026-12-05)

Budget: CPU p95 under 15 ms across 500 forward passes (`contracts/state_schema.json`, `cpu_inference_p95_ms_budget`).

Command: `python audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt --report <path outside the repo>` (without `--report` the script overwrites this file). It times 500 forward passes at batch 1 after 10 warm-up passes, on `stable_release/v4-frozen/model.pt` (sha256 `7866e551`, 1,742,593 parameters).

Machine: AMD Ryzen 9 8945HX (16 cores, 32 threads), 31.8 GB RAM, Windows 11, Python 3.12.10, torch 2.15.0+cpu, plugged in. No other Python jobs were running; total CPU load was at most 11% before each timed window.

| Threads | Run 1 p95 | Run 2 p95 | Run 3 p95 | Median per run |
| --- | --- | --- | --- | --- |
| default (torch uses 16) | 3.07 ms | 2.75 ms | 3.01 ms | 2.38, 2.29, 2.42 ms |
| 1 (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`) | 3.89 ms | 3.90 ms | 3.62 ms | 3.44, 3.46, 3.40 ms |

All 6 runs exited with code 0 and every timed pass was under 4.6 ms. With `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, torch runs 1 intra-op thread, but its second (inter-op) pool stays at 16. Measured on one laptop only. On the same laptop with other jobs running, 6 earlier runs gave p95 4.77 to 7.94 ms, so the result depends on machine load.
