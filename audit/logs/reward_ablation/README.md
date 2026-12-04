# Reward ablation logs (Dec 4)

Per-update metrics written by `ml/train_ppo_league.py` for the two reward configs. Each run trained from blank weights on CPU with W&B off:

```bash
python ml/train_ppo_league.py --config ml/configs/ablation_reward_balanced.yaml --out runs/reward_balanced --no-wandb
python ml/train_ppo_league.py --config ml/configs/ablation_reward_defense.yaml --out runs/reward_defense --no-wandb
```

| File | Config | Seed | Steps | Final win_rate | Final mean_return |
| --- | --- | --- | --- | --- | --- |
| `reward_balanced.csv` | `ablation_reward_balanced.yaml` | 202 | 250,880 | 0.3750 | -3.7055 |
| `reward_defense.csv` | `ablation_reward_defense.yaml` | 201 | 250,880 | 0.2500 | -8.1447 |

Each eval plays 12 games, and each config ran with 1 seed, so the gap is small and noisy. The checkpoints are not committed.
