import json

import torch

from export.export_ts import export


def test_export_round_trip(cfg, tmp_path):
    res = export(cfg, tag="test", seed=0, out_dir=tmp_path)
    assert res["pt"].exists() and res["json"].exists()
    assert res["pt"].name.startswith("test_") and res["pt"].name.endswith("M.pt")
    meta = json.loads(res["json"].read_text())
    assert meta["weights"] == "untrained random weights"
    assert meta["param_count"] < cfg["param_cap"]
    loaded = torch.jit.load(str(res["pt"]), map_location="cpu")
    m = cfg["model"]
    out = loaded(torch.rand(1, m["spatial_channels"], m["height"], m["width"]), torch.rand(1, m["global_dim"]))
    assert [tuple(o.shape) for o in out] == [(1, 5), (1, 5, 96), (1, 1), (1, 1)]


def test_export_from_state_dict(cfg, tmp_path):
    from ml.model import build_model

    sd_path = tmp_path / "sd.pt"
    torch.save(build_model(cfg, seed=2).state_dict(), sd_path)
    res = export(cfg, tag="fromckpt", seed=0, ckpt=sd_path, out_dir=tmp_path)
    meta = json.loads(res["json"].read_text())
    assert "sd.pt" in meta["weights"]
