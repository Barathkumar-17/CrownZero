"""BC data source wiring: synthetic default (bc.yaml) vs real recordings (bc_real.yaml)."""
import math

import pytest
import yaml

from ml.bc_data import list_matches
from ml.train_bc import ROOT, main, train


def _cfg(name, tmp_path, **over):
    cfg = yaml.safe_load((ROOT / "ml" / "configs" / name).read_text())
    cfg.update(out_dir=str(tmp_path / "runs"), batch_size=32, **over)
    return cfg


def test_bc_yaml_stays_synthetic():
    cfg = yaml.safe_load((ROOT / "ml" / "configs" / "bc.yaml").read_text())
    assert cfg["synthetic"] is True and "raw" not in cfg
    real = yaml.safe_load((ROOT / "ml" / "configs" / "bc_real.yaml").read_text())
    assert real["synthetic"] is False and real["loss_weights"]["elixir"] == 0.0
    assert set(real["raw"]) >= {"human_dir", "yt_dir"}


def test_synthetic_train_loss_goes_down(tmp_path):
    cfg = _cfg("bc.yaml", tmp_path, data_dir=str(tmp_path / "synth"), synthetic_matches=8, synthetic_T=50,
               epochs=5)
    res = train(cfg, max_minutes=2)
    hist = res["history"]
    assert len(hist) >= 2
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]


def test_real_path_end_to_end(tmp_path):
    pytest.importorskip("data.real_matches")
    from data.fake_recordings import write_fake_human_match

    human, yt, processed = tmp_path / "human", tmp_path / "yt", tmp_path / "processed"
    human.mkdir()
    yt.mkdir()
    for i in range(3):
        write_fake_human_match(human / f"match_{i}", T=40, seed=i)
    cfg = _cfg("bc_real.yaml", tmp_path, data_dir=str(processed), epochs=2,
               raw={"human_dir": str(human), "yt_dir": str(yt)})
    res = train(cfg, max_minutes=1)

    assert len(list_matches(processed)) == 3
    assert res["history"]
    for row in res["history"]:
        for k, v in row.items():
            if k.startswith(("train_loss", "val_loss")):
                assert math.isfinite(v), k


def test_empty_recordings_name_both_dirs(tmp_path, capsys):
    real = pytest.importorskip("data.real_matches")
    human, yt = tmp_path / "hm_empty", tmp_path / "yt_empty"
    human.mkdir()
    yt.mkdir()
    cfg = _cfg("bc_real.yaml", tmp_path, data_dir=str(tmp_path / "processed"),
               raw={"human_dir": str(human), "yt_dir": str(yt)})
    with pytest.raises(real.EmptyDataError, match=r"(?s)(hm_empty.*yt_empty|yt_empty.*hm_empty)"):
        train(cfg)

    cfg_path = tmp_path / "bc_real.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    assert main(["--config", str(cfg_path)]) == 1
    err = capsys.readouterr().err
    assert "hm_empty" in err and "yt_empty" in err and "Traceback" not in err
