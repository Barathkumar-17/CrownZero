import math
import random

import numpy as np
import pytest
import yaml

from ml.bc_data import BCDataset, DataFormatError, make_synthetic, match_key, split_matches, validate_npz
from ml.masks import WAIT_INDEX
from ml.train_bc import ROOT, main


def test_synthetic_valid_and_mostly_wait(tmp_path):
    files = make_synthetic(4, 50, seed=0, out_dir=tmp_path)
    ds = BCDataset(files)
    assert len(ds) == 200
    wait_frac = (ds.t["card_label"] == WAIT_INDEX).float().mean().item()
    assert 0.7 < wait_frac < 0.95


def test_split_by_match(tmp_path):
    files = make_synthetic(5, 10, seed=0, out_dir=tmp_path)
    tr, va = split_matches(files, 0.2, seed=0)
    assert len(va) == 1 and len(tr) == 4 and not set(tr) & set(va)



def _mirrored_pairs(tmp_path, use_match_id):
    """10 matches, each saved as an original and a mirrored copy (own file)."""
    files = []
    for m in range(10):
        for k, suffix in enumerate(("", "_mirror")):
            # with match_id the stems are unrelated, so only the array can pair them
            name = f"rec_{2 * m + k:03d}" if use_match_id else f"m{m:02d}{suffix}"
            p = tmp_path / f"{name}.npz"
            extra = {"match_id": np.array(f"src_{m:02d}")} if use_match_id else {}
            np.savez(p, x=np.zeros(1), **extra)
            files.append(p)
    return files


def _old_file_level_split(files, val_split, seed):
    files = list(files)
    rng = random.Random(seed)
    rng.shuffle(files)
    n_val = min(len(files) - 1, max(1, round(len(files) * val_split)))
    return sorted(files[n_val:]), sorted(files[:n_val])


@pytest.mark.parametrize("use_match_id", [False, True])
def test_split_keeps_mirrored_copy_with_original(tmp_path, use_match_id):
    files = _mirrored_pairs(tmp_path, use_match_id)
    assert len({match_key(f) for f in files}) == 10
    old_leaks = 0
    for seed in range(50):
        tr, va = split_matches(files, 0.2, seed=seed)
        assert sorted(tr + va) == sorted(files) and va and tr
        assert not {match_key(f) for f in tr} & {match_key(f) for f in va}
        otr, ova = _old_file_level_split(files, 0.2, seed)
        old_leaks += bool({match_key(f) for f in otr} & {match_key(f) for f in ova})
    assert old_leaks > 0  # the old file-level split put some mirrored pair apart


def test_split_uses_original_match_id_even_if_mirror_stem_matches_another_file(tmp_path):
    original = tmp_path / "first.npz"
    other = tmp_path / "second.npz"
    mirror = tmp_path / "second_mirror.npz"
    np.savez(original, match_id="first")
    np.savez(other, match_id="second")
    np.savez(mirror, match_id="first")

    train, val = split_matches([original, other, mirror], 0.5, seed=0)
    assert {original, mirror} in (set(train), set(val))
    assert {other} in (set(train), set(val))


def test_match_key_strips_mirror_suffixes(tmp_path):
    for name in ("a_mirror", "a__MIRROR", "a_flip", "a_Flipped", "a"):
        p = tmp_path / f"{name}.npz"
        np.savez(p, x=np.zeros(1))
        assert match_key(p) == "a"


def test_match_key_rejects_mixed_match_ids(tmp_path):
    p = tmp_path / "mixed.npz"
    np.savez(p, match_id=np.array(["s_1", "s_2"]))
    with pytest.raises(DataFormatError, match=r"mixed\.npz.*'match_id'"):
        match_key(p)


def test_split_needs_two_distinct_matches(tmp_path):
    files = []
    for name in ("only", "only_mirror"):
        files.append(tmp_path / f"{name}.npz")
        np.savez(files[-1], x=np.zeros(1))
    with pytest.raises(ValueError, match="at least 2 distinct matches"):
        split_matches(files, 0.2, seed=0)

def test_validation_names_file_and_array(tmp_path):
    f = make_synthetic(1, 10, seed=0, out_dir=tmp_path)[0]
    arrays = dict(np.load(f))
    arrays["global_vec"] = arrays["global_vec"].astype(np.float64)
    bad = tmp_path / "bad.npz"
    np.savez(bad, **arrays)
    with pytest.raises(DataFormatError, match=r"bad\.npz.*'global_vec'.*dtype"):
        validate_npz(bad)


def test_bc_one_epoch_end_to_end(tmp_path):
    data_dir = tmp_path / "data"
    make_synthetic(4, 50, seed=0, out_dir=data_dir)
    cfg = yaml.safe_load((ROOT / "ml" / "configs" / "bc.yaml").read_text())
    cfg.update(data_dir=str(data_dir), synthetic=False, epochs=1, out_dir=str(tmp_path / "runs"), batch_size=32)
    cfg_path = tmp_path / "bc.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    assert main(["--config", str(cfg_path), "--max-minutes", "1"]) == 0

    run_dir = tmp_path / "runs" / "ablation0_bc_synth_seed0"
    for name in ["best.pt", "config.yaml", "metrics.csv"]:
        assert (run_dir / name).exists(), name
    rows = (run_dir / "metrics.csv").read_text().strip().splitlines()
    header, last = rows[0].split(","), rows[-1].split(",")
    for k, v in zip(header, last):
        if "loss" in k:
            assert math.isfinite(float(v)), k
    assert list(run_dir.glob("ablation0_bc_synth_seed0_*M.pt"))
    assert list(run_dir.glob("ablation0_bc_synth_seed0_*M.json"))


def _one_play_match(tmp_path, hand_id, zone):
    """1-frame match: slot 0 holds deck card hand_id and is played at zone; troop mask = rows 4..7."""
    f = make_synthetic(1, 1, seed=0, out_dir=tmp_path)[0]
    a = dict(np.load(f))
    a["global_vec"][0, 4:8] = [hand_id, 0, 1, 2]
    a["card_label"][:] = 1
    a["card_mask"][:] = True
    a["zone_label"][:] = zone
    a["zone_mask"][:] = False
    a["zone_mask"][0, 48:] = True  # tactical rows 4..7
    p = tmp_path / f"play_{hand_id}_{zone}.npz"
    np.savez(p, **a)
    return p


def test_spell_may_target_any_zone(tmp_path):
    from contracts.validators import SPELL_IDS

    spell = min(SPELL_IDS)
    arrays = validate_npz(_one_play_match(tmp_path, spell, zone=5))  # enemy side, troop-illegal
    zm = arrays["zone_mask"]
    assert zm.shape == (1, 5, 96)
    assert zm[0, 1].all()  # spell slot: every zone
    assert zm[0, 2].sum() == 48  # troop slots: troop mask only


def test_troop_outside_mask_rejected(tmp_path):
    from contracts.validators import SPELL_IDS

    troop = min(set(range(8)) - SPELL_IDS)
    with pytest.raises(DataFormatError, match=r"'zone_label'.*illegal"):
        validate_npz(_one_play_match(tmp_path, troop, zone=5))
