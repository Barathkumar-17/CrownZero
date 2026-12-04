import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import validators as v  # noqa: E402
from data import state_action_inferrer as inf  # noqa: E402
from data.tap_labels import FrameLabels, label_frames, load_tap_log  # noqa: E402

ARENA = (0.0, 0.0, 1.0, 1.0)  # synthetic: the whole screen is the arena


def frame(ts, hand, elixir, next_card=-1):
    """A valid synthetic state: hand ids (-1 = empty), elixir in whole units."""
    base = v.mock_state_frame(0)
    g = base.global_vector.copy()
    g[v.G_ELIXIR] = elixir / 10
    g[v.G_HAND_IDS] = hand
    g[v.G_HAND_COSTS] = [0.0 if c < 0 else v.CARD_COSTS[c] / 10 for c in hand]
    g[v.G_NEXT_CARD] = next_card
    f = v.StateFrame(ts, "local_sim", base.spatial_grid, g, v.expected_card_mask(g), base.legal_tile_mask)
    return v.validate_state_message(v.encode_state_message(f))  # every test state must pass the contract


def tap_at(ts, row, col):
    """Screen-fraction tap at the centre of tactical [row, col] (inverse of tap_to_zone on ARENA)."""
    return inf.Tap(ts, (col + 0.5) / 12, (row + 0.5) / 8)


def assert_kept_plays_legal(frames, labels):
    for i in np.flatnonzero(labels.keep):
        c, z = int(labels.card_label[i]), int(labels.zone_label[i])
        v.validate_action_for_state(c, [z // 12, z % 12], frames[i])


# knight=0 (3), archers=1 (3), giant=2 (5), musketeer=3 (4), fireball=6 (4, spell)
def test_troop_play_with_tap_is_kept_with_card_and_zone():
    frames = [frame(0, [0, 1, 2, 3], 6, next_card=4), frame(500, [4, 1, 2, 3], 3, next_card=5), frame(1000, [4, 1, 2, 3], 3)]
    lab = label_frames(frames, [tap_at(300, 6, 5)], ARENA)
    assert (lab.card_label[0], lab.zone_label[0], lab.keep[0]) == (1, 6 * 12 + 5, True)
    assert_kept_plays_legal(frames, lab)


def test_spell_tap_on_enemy_side_is_kept():
    frames = [frame(0, [0, 6, 2, 3], 5), frame(500, [0, -1, 2, 3], 1)]
    lab = label_frames(frames, [tap_at(200, 1, 3)], ARENA)
    assert (lab.card_label[0], lab.zone_label[0], lab.keep[0]) == (2, 1 * 12 + 3, True)
    assert_kept_plays_legal(frames, lab)


def test_play_without_tap_is_not_kept():
    frames = [frame(0, [0, 1, 2, 3], 6), frame(500, [-1, 1, 2, 3], 3), frame(1000, [-1, 1, 2, 3], 4)]
    lab = label_frames(frames, [], ARENA)
    assert not lab.keep[0] and lab.card_label[0] == 0 and lab.zone_label[0] == 0
    assert lab.keep[1] and lab.card_label[1] == 0  # the next tick is a wait


def test_troop_tap_on_enemy_side_is_not_kept():
    frames = [frame(0, [0, 1, 2, 3], 5), frame(500, [-1, 1, 2, 3], 2)]
    assert not label_frames(frames, [tap_at(200, 1, 3)], ARENA).keep[0]


def test_waits_are_kept_with_zone_zero():
    frames = [frame(t, [0, 1, 2, 3], 2) for t in (0, 500, 1000, 1500)]
    lab = label_frames(frames, [], ARENA)
    assert lab.keep[:3].all()
    assert (lab.card_label == 0).all() and (lab.zone_label == 0).all()


def test_segment_end_and_rejected_play_are_not_kept():
    # gap of 5 s: frame 1 ends segment one, frame 3 is the last frame overall
    frames = [frame(0, [0, 1, 2, 3], 2), frame(500, [0, 1, 2, 3], 2), frame(5500, [0, 1, 2, 3], 2), frame(6000, [0, 1, 2, 3], 2)]
    assert label_frames(frames, [], ARENA).keep.tolist() == [True, False, True, False]
    # giant (5) unaffordable at 4 elixir, but the hand changed: inferrer rejects it
    rejected = [frame(0, [2, 1, 0, 3], 4, next_card=4), frame(500, [4, 1, 0, 3], 0)]
    assert not label_frames(rejected, [], ARENA).keep.any()


def test_dtypes_and_shapes():
    frames = [frame(0, [0, 1, 2, 3], 6, next_card=4), frame(500, [4, 1, 2, 3], 3), frame(1000, [4, 1, 2, 3], 3)]
    lab = label_frames(frames, [tap_at(300, 6, 5)], ARENA)
    assert isinstance(lab, FrameLabels)
    for arr, dt in ((lab.card_label, np.int64), (lab.zone_label, np.int64), (lab.keep, np.bool_)):
        assert arr.dtype == dt and arr.shape == (3,)
    empty = label_frames([], [], ARENA)
    assert empty.card_label.shape == empty.zone_label.shape == empty.keep.shape == (0,)


def test_load_tap_log_reads_jsonl_sorted(tmp_path):
    path = tmp_path / "taps.jsonl"
    rows = [{"timestamp_ms": 900, "x": 0.25, "y": 0.5}, {"timestamp_ms": 300, "x": 0.4583, "y": 0.8125}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")
    taps = load_tap_log(path)
    assert taps == [inf.Tap(300, 0.4583, 0.8125), inf.Tap(900, 0.25, 0.5)]
    frames = [frame(0, [0, 1, 2, 3], 6, next_card=4), frame(500, [4, 1, 2, 3], 3), frame(1000, [4, 1, 2, 3], 3)]
    lab = label_frames(frames, taps, ARENA)
    assert (lab.card_label[0], lab.zone_label[0], lab.keep[0]) == (1, 6 * 12 + 5, True)


def test_every_kept_play_is_legal_on_a_longer_sequence():
    frames = [
        frame(0, [0, 1, 6, 3], 9, next_card=2),     # knight played -> tap (5, 2)
        frame(500, [2, 1, 6, 3], 6, next_card=4),   # fireball played -> tap (0, 7) enemy side
        frame(1000, [2, 1, 4, 3], 2, next_card=5),  # wait
        frame(1500, [2, 1, 4, 3], 3, next_card=5),  # archers played, no tap
        frame(2000, [2, 5, 4, 3], 0, next_card=0),
        frame(2500, [2, 5, 4, 3], 1, next_card=0),
    ]
    lab = label_frames(frames, [tap_at(200, 5, 2), tap_at(900, 0, 7)], ARENA)
    assert lab.card_label.tolist() == [1, 3, 0, 0, 0, 0]
    assert lab.zone_label.tolist() == [5 * 12 + 2, 0 * 12 + 7, 0, 0, 0, 0]
    assert lab.keep.tolist() == [True, True, True, False, True, False]
    assert_kept_plays_legal(frames, lab)
