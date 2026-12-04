import math

import numpy as np
import pytest
import yaml

from ml.bc_data import BCDataset, DataFormatError, make_synthetic, split_matches, validate_npz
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
