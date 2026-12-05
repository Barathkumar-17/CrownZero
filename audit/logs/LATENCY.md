Latency note: p95 latency depends on machine load and torch thread count. The frozen 6.45M-step checkpoint (`stable_release/v4-frozen/model.pt`, sha256 `bbd04bfd`) measured **4.99 ms** CPU p95 across 500 forward passes (3x under the 15.0 ms budget).

## Measured latency (2026-12-05)

Budget: CPU p95 under 15 ms across 500 forward passes (`contracts/state_schema.json`, `cpu_inference_p95_ms_budget`).

Command: `python audit/verify_submission.py --checkpoint stable_release/v4-frozen/model.pt` times 500 CPU forward passes at batch 1 after 10 warm-up passes on `stable_release/v4-frozen/model.pt` (sha256 `bbd04bfd`, 1,742,593 parameters).

In addition, the 10-match endurance and chaos stress test (`python scripts/stress_test_10_matches.py --checkpoint stable_release/v4-frozen/model.pt --matches 10`) passed with 0 exceptions, 2,984/2,984 validator checks (100%), 0 legality violations, and CPU inference latency p50 `4.54 ms`, p95 `6.26 ms` (budget `< 15.0 ms`).
