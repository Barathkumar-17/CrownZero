"""ml/train_bc_league.py must split train/val by match, never by frame."""
import numpy as np

from ml.train_bc_league import TrajectoryBCDataset, split_by_match, train_bc


def test_no_match_on_both_sides():
    ep = np.repeat(np.arange(10), 30)  # 10 matches x 30 frames
    tr, va = split_by_match(ep, 0.2, seed=3)
    assert set(ep[tr]).isdisjoint(set(ep[va]))
    assert len(set(ep[va])) == 2 and len(tr) + len(va) == len(ep)
    assert split_by_match(ep, 0.2, seed=3) == (tr, va)  # deterministic for a seed


def test_single_match_has_no_validation_and_tiny_split_keeps_one_val_match():
    assert split_by_match(np.zeros(50, np.int64), 0.2, seed=0)[1] == []
    tr, va = split_by_match(np.repeat(np.arange(3), 5), 0.01, seed=0)
    assert len(set(np.repeat(np.arange(3), 5)[va])) == 1 and tr


def _match(path, n, seed):
    rng = np.random.default_rng(seed)
    np.savez(path, spatial_grid=rng.random((n, 14, 16, 12), dtype=np.float32),
             global_vector=rng.random((n, 20), dtype=np.float32),
             action_card_slot=rng.integers(0, 5, n), action_zone_xy=rng.integers(0, 8, (n, 2)))


def test_files_are_separate_matches_and_train_bc_reports_the_split(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for i in range(4):
        _match(data / f"m{i}.npz", 12, i)
    ds = TrajectoryBCDataset(data)
    assert len(set(ds.episode_id.tolist())) == 4
    s = train_bc({"variant": "final", "frame_stack": 4, "epochs": 1, "batch_size": 8, "val_split": 0.25, "seed": 1},
                 data_path=data, out_dir=tmp_path / "out", device_name="cpu", use_wandb=False)
    assert (s["train_matches"], s["val_matches"]) == (3, 1)
    assert (s["train_frames"], s["val_frames"]) == (36, 12)
