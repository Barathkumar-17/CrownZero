"""data/real_matches.py on fake recordings (numpy only). The labeller is replaced by small fakes."""
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import data.tap_labels  # noqa: F401,E402
except ModuleNotFoundError as e:  # built in parallel; these tests never call it
    if e.name != "data.tap_labels":
        raise
    stub = types.ModuleType("data.tap_labels")

    @dataclass
    class FrameLabels:
        card_label: np.ndarray
        zone_label: np.ndarray
        keep: np.ndarray

    def _missing(*_a, **_k):
        raise AssertionError("data.tap_labels stub: monkeypatch it in the test")

    stub.FrameLabels, stub.label_frames, stub.load_tap_log = FrameLabels, _missing, _missing
    sys.modules["data.tap_labels"] = stub

from contracts import validators as v  # noqa: E402
from data import real_matches as rm  # noqa: E402
from data.fake_recordings import write_fake_human_match  # noqa: E402
from data.state_action_inferrer import MAX_GAP_MS  # noqa: E402

Labels = sys.modules["data.tap_labels"].FrameLabels


def all_wait(frames, taps, arena=None):
    T = len(frames)
    return Labels(np.zeros(T, np.int64), np.zeros(T, np.int64), np.ones(T, bool))


@pytest.fixture(autouse=True)
def fake_labeller(monkeypatch):
    monkeypatch.setattr(rm, "load_tap_log", lambda path: [])
    monkeypatch.setattr(rm, "label_frames", all_wait)


@pytest.fixture
def dirs(tmp_path):
    human, yt, out = tmp_path / "human_matches", tmp_path / "yt_frames", tmp_path / "processed"
    human.mkdir()
    yt.mkdir()
    return human, yt, out


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def states(folder):
    return load(folder / "states.npz")


def rewrite_states(folder, **changes):
    s = states(folder)
    s.update(changes)
    np.savez_compressed(folder / "states.npz", **s)


def test_empty_dirs_raise_naming_both(dirs):
    human, yt, out = dirs
    with pytest.raises(rm.EmptyDataError) as e:
        rm.build_processed(human, yt, out)
    msg = str(e.value)
    assert str(human) in msg and str(yt) in msg and "state_extractor.py live" in msg
    assert not out.exists()


def test_gitkeep_only_and_missing_dirs_raise(dirs, tmp_path):
    human, yt, out = dirs
    (human / ".gitkeep").touch()
    (yt / ".gitkeep").touch()
    (human / "frames_only").mkdir()  # a folder without states.npz is not a match
    with pytest.raises(rm.EmptyDataError, match="gitkeep"):
        rm.build_processed(human, yt, out)
    with pytest.raises(rm.EmptyDataError):
        rm.build_processed(tmp_path / "nope1", tmp_path / "nope2", out)


def test_fake_recording_passes_the_contract(tmp_path):
    d = write_fake_human_match(tmp_path / "m", T=30, seed=3)
    frames = rm.load_states(d / "states.npz")
    assert len(frames) == 30
    for f in frames:
        v.validate_state_message(v.encode_state_message(f))
    taps = [json.loads(l) for l in (d / "taps.jsonl").read_text().splitlines()]
    arena = [t for t in taps if t["y"] < 0.8]
    assert arena, "expected arena taps"
    ts = np.array([f.timestamp_ms for f in frames])
    hands = np.stack([f.global_vector[v.G_HAND_IDS] for f in frames])
    for t in arena:  # each arena tap falls between two states whose hands differ
        i = int(np.searchsorted(ts, t["timestamp_ms"])) - 1
        assert not np.array_equal(hands[i], hands[i + 1])
    assert not (write_fake_human_match(tmp_path / "n", T=5, with_taps=False) / "taps.jsonl").exists()


def test_fake_match_writes_one_file_in_data_format(dirs):
    human, yt, out = dirs
    (human / ".gitkeep").touch()
    write_fake_human_match(human / "match_0001", T=40)
    paths = rm.build_processed(human, yt, out)
    assert paths == [out / "human_match_0001.npz"]
    a = load(paths[0])
    N = 40
    expect = {
        "spatial": ((N, 56, 16, 12), np.float32), "global_vec": ((N, 20), np.float32),
        "card_label": ((N,), np.int64), "zone_label": ((N,), np.int64),
        "card_mask": ((N, 5), np.bool_), "zone_mask": ((N, 96), np.bool_),
        "win_label": ((N,), np.float32), "enemy_elixir": ((N,), np.float32),
    }
    for k, (shape, dt) in expect.items():
        assert a[k].shape == shape and a[k].dtype == dt, k
    assert str(a["match_id"]) == "human_match_0001" and "__" not in paths[0].name
    assert (a["enemy_elixir"] == 0.5).all()
    s = states(human / "match_0001")
    np.testing.assert_array_equal(a["card_mask"], s["legal_card_mask"].astype(bool))
    np.testing.assert_array_equal(a["zone_mask"], s["legal_tile_mask"].reshape(N, 96).astype(bool))
    np.testing.assert_array_equal(a["global_vec"], s["global_vector"])


def test_stack_is_oldest_first_and_repeats_first_frame(dirs):
    human, yt, out = dirs
    d = write_fake_human_match(human / "m1", T=20)
    s = states(d)
    ts = s["timestamps"].copy()
    ts[10:] += MAX_GAP_MS + 1  # a gap: frame 10 starts a new segment
    rewrite_states(d, timestamps=ts)
    sp = load(rm.build_processed(human, yt, out)[0])["spatial"].reshape(20, 4, 14, 16, 12)
    g = s["spatial_grid"]

    def expect(t, start):
        return [g[max(start, t - 3 + k)] for k in range(4)]

    for t in range(20):
        np.testing.assert_array_equal(sp[t], expect(t, 0 if t < 10 else 10), err_msg=f"frame {t}")
    np.testing.assert_array_equal(sp[0], [g[0]] * 4)
    np.testing.assert_array_equal(sp[11], [g[10], g[10], g[10], g[11]])
    np.testing.assert_array_equal(sp[15][-1], g[15])  # current frame last (channels 42..55)


def test_gap_of_exactly_max_gap_keeps_stacking(tmp_path):
    d = write_fake_human_match(tmp_path / "m", T=6)
    ts = states(d)["timestamps"].copy()
    ts[3:] += MAX_GAP_MS - 500  # consecutive gap == MAX_GAP_MS
    rewrite_states(d, timestamps=ts)
    frames = rm.load_states(d / "states.npz")
    sp = rm.stack_frames(frames).reshape(6, 4, 14, 16, 12)
    np.testing.assert_array_equal(sp[3][2], frames[2].spatial_grid)


def first_legal_troop(frames):
    for t, f in enumerate(frames):
        for slot in range(4):
            cid = int(f.global_vector[v.G_HAND_IDS][slot])
            if f.legal_card_mask[slot + 1] and cid not in v.SPELL_IDS:
                return t, slot + 1
    raise AssertionError("no legal troop play in the fake match")


def test_only_kept_frames_and_play_labels_written(dirs, monkeypatch):
    human, yt, out = dirs
    d = write_fake_human_match(human / "m", T=30)
    frames = rm.load_states(d / "states.npz")
    t_play, slot = first_legal_troop(frames)
    zone = 5 * 12 + 4  # row 5: a troop row, legal in the fake tile mask

    def labeller(frames, taps, arena=None):
        T = len(frames)
        card, z = np.zeros(T, np.int64), np.full(T, 77, np.int64)  # zone ignored (stored 0) on waits
        card[t_play], z[t_play] = slot, zone
        keep = np.arange(T) % 3 != 1
        keep[t_play] = True
        return Labels(card, z, keep)

    monkeypatch.setattr(rm, "label_frames", labeller)
    a = load(rm.build_processed(human, yt, out)[0])
    kept = np.flatnonzero(labeller(frames, []).keep)
    assert len(a["card_label"]) == len(kept) < 30
    np.testing.assert_array_equal(a["global_vec"], states(d)["global_vector"][kept])
    j = int(np.flatnonzero(kept == t_play)[0])
    assert a["card_label"][j] == slot and a["zone_label"][j] == zone
    assert (a["zone_label"][a["card_label"] == 0] == 0).all()


def test_illegal_labels_dropped_and_spells_target_any_zone(dirs, monkeypatch, capsys):
    human, yt, out = dirs
    d = write_fake_human_match(human / "m", T=8)
    g = states(d)["global_vector"].copy()
    g[:, v.G_ELIXIR] = 1.0  # everything affordable
    g[:, v.G_HAND_IDS] = [0, 6, 1, 2]  # knight, fireball (spell), archers, giant
    g[:, v.G_HAND_COSTS] = [v.CARD_COSTS[c] / 10 for c in (0, 6, 1, 2)]
    cm = np.stack([v.expected_card_mask(x) for x in g])
    rewrite_states(d, global_vector=g, legal_card_mask=cm)

    def labeller(frames, taps, arena=None):
        card = np.array([0, 2, 1, 1, 0, 3, 0, 0], np.int64)
        zone = np.array([0, 1 * 12 + 3, 1 * 12 + 3, 5 * 12, 0, 6 * 12 + 1, 0, 0], np.int64)
        return Labels(card, zone, np.ones(8, bool))
    # frame 1: fireball in enemy row 1 -> legal (spell); frame 2: knight in row 1 -> illegal troop tile
    monkeypatch.setattr(rm, "label_frames", labeller)
    a = load(rm.build_processed(human, yt, out)[0])
    assert len(a["card_label"]) == 7
    assert list(a["card_label"][:3]) == [0, 2, 1] and a["zone_label"][1] == 15
    assert "dropped 1 kept frame" in capsys.readouterr().err


def test_unaffordable_card_label_dropped(dirs, monkeypatch):
    human, yt, out = dirs
    d = write_fake_human_match(human / "m", T=6)
    frames = rm.load_states(d / "states.npz")
    bad = [t for t, f in enumerate(frames) if not f.legal_card_mask[1:].all()]
    assert bad
    t, slot = bad[0], int(np.flatnonzero(~frames[bad[0]].legal_card_mask.astype(bool))[0])

    def labeller(frames, taps, arena=None):
        card = np.zeros(6, np.int64)
        card[t] = slot
        return Labels(card, np.full(6, 60, np.int64), np.ones(6, bool))

    monkeypatch.setattr(rm, "label_frames", labeller)
    a = load(rm.build_processed(human, yt, out)[0])
    assert len(a["card_label"]) == 5 and (a["card_label"] == 0).all()


def test_nothing_kept_raises(dirs, monkeypatch):
    human, yt, out = dirs
    write_fake_human_match(human / "m", T=5)
    monkeypatch.setattr(rm, "label_frames", lambda f, t, arena=None: Labels(
        np.zeros(5, np.int64), np.zeros(5, np.int64), np.zeros(5, bool)))
    with pytest.raises(rm.EmptyDataError, match="no frame was kept"):
        rm.build_processed(human, yt, out)


@pytest.mark.parametrize("result,expected", [(True, 1.0), (False, 0.0), (None, 0.5)])
def test_win_label(dirs, capsys, result, expected):
    human, yt, out = dirs
    d = write_fake_human_match(human / "m", T=6)
    if result is not None:
        (d / "result.json").write_text(json.dumps({"win": result}))
    a = load(rm.build_processed(human, yt, out)[0])
    assert (a["win_label"] == expected).all()
    assert ("no result.json" in capsys.readouterr().err) == (result is None)


def test_win_label_ignores_towers(dirs):
    human, yt, out = dirs
    d = write_fake_human_match(human / "m", T=6)
    g = states(d)["global_vector"].copy()
    g[-1, 16:19] = 0.0  # all enemy towers read as 0: still unknown without result.json
    rewrite_states(d, global_vector=g)
    assert (load(rm.build_processed(human, yt, out)[0])["win_label"] == 0.5).all()
    (d / "result.json").write_text('{"win": false}')  # result.json is authoritative
    assert (load(rm.build_processed(human, yt, out)[0])["win_label"] == 0.0).all()


def test_bad_result_json(dirs):
    human, yt, out = dirs
    d = write_fake_human_match(human / "m", T=4)
    (d / "result.json").write_text('{"win": "yes"}')
    with pytest.raises(ValueError, match="result.json"):
        rm.build_processed(human, yt, out)


def test_invalid_states_row_names_file_and_row(dirs):
    human, yt, out = dirs
    d = write_fake_human_match(human / "m", T=10)
    g = states(d)["global_vector"].copy()
    g[7, v.G_ELIXIR] = 2.0  # elixir_norm outside 0..1
    rewrite_states(d, global_vector=g)
    with pytest.raises(v.ContractError, match=r"states\.npz: row 7 .*global_vector"):
        rm.build_processed(human, yt, out)


def test_inconsistent_mask_row_rejected(tmp_path):
    d = write_fake_human_match(tmp_path / "m", T=5)
    tm = states(d)["legal_tile_mask"].copy()
    tm[2, 6, 3] = 0
    rewrite_states(d, legal_tile_mask=tm)
    with pytest.raises(v.ContractError, match="row 2 .*legal_tile_mask inconsistent"):
        rm.load_states(d / "states.npz")


def test_yt_manifest_and_both_sources(dirs):
    human, yt, out = dirs
    write_fake_human_match(human / "match_0001", T=6)
    write_fake_human_match(yt / "match_0001", T=7, seed=1)
    write_fake_human_match(yt / "unlisted", T=5)  # not in the manifest: ignored
    (yt / "manifest.json").write_text(json.dumps([{"match": "match_0001", "source_url": "https://example.com/v"}]))
    paths = rm.build_processed(human, yt, out)
    assert [p.name for p in paths] == ["human_match_0001.npz", "yt_match_0001.npz"]
    a = load(paths[1])
    assert str(a["match_id"]) == "yt_match_0001" and len(a["card_label"]) == 7


def test_yt_only(dirs):
    human, yt, out = dirs
    write_fake_human_match(yt / "m7", T=5)
    (yt / "manifest.json").write_text(json.dumps([{"match": "m7"}]))
    assert [p.name for p in rm.build_processed(human, yt, out)] == ["yt_m7.npz"]


def test_missing_taps_errors(dirs):
    human, yt, out = dirs
    write_fake_human_match(human / "m", T=5, with_taps=False)
    with pytest.raises(FileNotFoundError, match=r"(?s)m: has states.npz but no taps.jsonl.*tap_logger"):
        rm.build_processed(human, yt, out)


@pytest.mark.parametrize("make,missing", [("states", "taps.jsonl"), ("taps", "states.npz"), (None, "states.npz")])
def test_yt_missing_files_error(dirs, make, missing):
    human, yt, out = dirs
    d = yt / "match_0002"
    if make == "states":
        write_fake_human_match(d, T=4, with_taps=False)
    elif make == "taps":
        d.mkdir()
        (d / "taps.jsonl").write_text("")
    (yt / "manifest.json").write_text(json.dumps([{"match": "match_0002"}]))
    with pytest.raises(FileNotFoundError) as e:
        rm.build_processed(human, yt, out)
    assert "match_0002" in str(e.value) and f"no {missing}" in str(e.value)


@pytest.mark.parametrize("manifest", ['{"match": "a"}', "[1]", "not json", '[{"match": "a"}, {"match": "a"}]'])
def test_bad_manifest(dirs, manifest):
    human, yt, out = dirs
    (yt / "manifest.json").write_text(manifest)
    with pytest.raises(ValueError, match="manifest.json"):
        rm.build_processed(human, yt, out)


def test_double_underscore_name_rejected(dirs):
    human, yt, out = dirs
    write_fake_human_match(human / "match__1", T=4)
    with pytest.raises(ValueError, match="__"):
        rm.build_processed(human, yt, out)


def test_stale_outputs_removed_others_kept(dirs, capsys):
    human, yt, out = dirs
    write_fake_human_match(human / "match_0001", T=5)
    rm.build_processed(human, yt, out)
    (out / "synthetic_000_0000.npz").write_bytes(b"x")
    (out / "notes.txt").write_text("keep")
    (human / "match_0001").rename(human / "match_0002")
    assert rm.build_processed(human, yt, out) == [out / "human_match_0002.npz"]
    assert sorted(p.name for p in out.iterdir()) == ["human_match_0002.npz", "notes.txt", "synthetic_000_0000.npz"]
    assert "removed stale" in capsys.readouterr().err


def test_build_that_keeps_no_frame_deletes_nothing(dirs, monkeypatch):
    human, yt, out = dirs
    write_fake_human_match(human / "old_match", T=5)
    rm.build_processed(human, yt, out)
    (human / "old_match").rename(human / "new_match")  # old output is now stale
    monkeypatch.setattr(rm, "label_frames", lambda frames, taps, arena=None: Labels(
        np.zeros(len(frames), np.int64), np.zeros(len(frames), np.int64), np.zeros(len(frames), bool)))
    with pytest.raises(rm.EmptyDataError, match="no frame was kept"):
        rm.build_processed(human, yt, out)
    assert (out / "human_old_match.npz").exists()  # a failed build removes nothing

def test_same_recording_in_both_sources_written_once(dirs, capsys):
    human, yt, out = dirs
    write_fake_human_match(yt / "a_copy", T=6)
    write_fake_human_match(human / "z_match", T=6)  # same seed and T: identical states.npz
    write_fake_human_match(yt / "other", T=6, seed=1)
    (yt / "manifest.json").write_text(json.dumps([{"match": "other"}, {"match": "a_copy"}]))
    (out).mkdir()
    (out / "yt_a_copy.npz").write_bytes(b"old")  # an earlier build of the duplicate is cleaned up
    paths = rm.build_processed(human, yt, out)
    assert [p.name for p in paths] == ["human_z_match.npz", "yt_other.npz"]
    assert sorted(p.name for p in out.iterdir()) == ["human_z_match.npz", "yt_other.npz"]
    assert "skipped as a duplicate" in capsys.readouterr().err
