"""data/real_matches.py output feeds the BC trainer: validate_npz accepts it and BCDataset loads it."""
import sys
import types

import numpy as np
import pytest

try:
    import data.tap_labels  # noqa: F401
    REAL_LABELLER = True
except ModuleNotFoundError as e:
    if e.name != "data.tap_labels":
        raise
    REAL_LABELLER = False
    stub = types.ModuleType("data.tap_labels")
    stub.FrameLabels = types.SimpleNamespace
    stub.label_frames = stub.load_tap_log = None
    sys.modules["data.tap_labels"] = stub

from contracts.validators import G_HAND_IDS, SPELL_IDS  # noqa: E402
from data import real_matches as rm  # noqa: E402
from data.fake_recordings import write_fake_human_match  # noqa: E402
from ml.bc_data import BCDataset, SCHEMA, validate_npz  # noqa: E402


def play_every_legal_slot(frames, taps, arena=None):
    """Labels a legal play on most frames: troops on row 6, spells on enemy row 1."""
    T = len(frames)
    card, zone = np.zeros(T, np.int64), np.zeros(T, np.int64)
    for t, f in enumerate(frames):
        legal = np.flatnonzero(f.legal_card_mask[1:])
        if t % 4 and legal.size:
            slot = int(legal[t % legal.size])
            card[t] = slot + 1
            zone[t] = (1 if int(f.global_vector[G_HAND_IDS][slot]) in SPELL_IDS else 6) * 12 + t % 12
    return types.SimpleNamespace(card_label=card, zone_label=zone, keep=np.ones(T, bool))


def build(tmp_path, n=3):
    human, yt, out = tmp_path / "human_matches", tmp_path / "yt_frames", tmp_path / "processed"
    yt.mkdir(parents=True)
    for i in range(n):
        write_fake_human_match(human / f"match_{i:04d}", T=30 + i, seed=i)
    return rm.build_processed(human, yt, out)


def check(paths):
    assert paths
    for p in paths:
        arrays = validate_npz(p)
        assert len(arrays["card_label"]) > 0
    ds = BCDataset(paths)
    item = ds[0]
    assert set(item) == set(SCHEMA)
    assert item["spatial"].shape == (56, 16, 12) and item["zone_mask"].shape == (5, 96)
    return ds


def test_fixed_plays_pass_validate_npz(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, "load_tap_log", lambda path: [])
    monkeypatch.setattr(rm, "label_frames", play_every_legal_slot)
    ds = check(build(tmp_path))
    assert (ds.t["card_label"] > 0).sum() > 0
    assert len(ds) == 30 + 31 + 32


@pytest.mark.skipif(not REAL_LABELLER, reason="data/tap_labels.py not present")
def test_real_labeller_end_to_end(tmp_path):
    check(build(tmp_path))
