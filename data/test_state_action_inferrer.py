import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contracts import validators as v  # noqa: E402
from data import state_action_inferrer as inf  # noqa: E402

ARENA = (0.0, 0.0, 1.0, 1.0)  # synthetic: the whole screen is the arena
REAL_STATES = Path(__file__).resolve().parent / "dataset_store" / "phone_states" / "states_180.jsonl"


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
    """Screen-fraction tap at the centre of tactical [row, col] (inverse of tap_to_zone)."""
    return inf.Tap(ts, (col + 0.5) / 12, (row + 0.5) / 8)


# knight=0 (3), archers=1 (3), giant=2 (5), musketeer=3 (4), fireball=6 (4, spell)
def test_troop_play_gets_slot_from_hand_and_zone_from_tap():
    frames = [frame(0, [0, 1, 2, 3], 6, next_card=4), frame(500, [4, 1, 2, 3], 3, next_card=5), frame(1000, [4, 1, 2, 3], 3)]
    res = inf.infer(frames, [tap_at(300, 6, 5)], ARENA)
    play = res.labels[0]
    assert (play.kind, play.action_card_slot, play.card_id, play.action_zone_xy) == ("play", 1, 0, (6, 5))
    v.validate_action_for_state(play.action_card_slot, list(play.action_zone_xy), frames[0])
    assert res.labels[1].kind == "wait" and res.labels[1].action_card_slot == 0
    assert len(res.labels) == 2  # the last state has no successor, so no label


def test_play_without_tap_keeps_zone_unknown():
    frames = [frame(0, [0, 1, 2, 3], 6), frame(500, [-1, 1, 2, 3], 3)]
    (play,) = inf.infer(frames).labels
    assert play.kind == "play" and play.action_card_slot == 1 and play.action_zone_xy is None


def test_spell_tap_may_be_on_enemy_side_but_troop_tap_may_not():
    spell = [frame(0, [6, 1, 2, 3], 5), frame(500, [-1, 1, 2, 3], 1)]
    (s,) = inf.infer(spell, [tap_at(200, 1, 3)], ARENA).labels
    assert s.action_zone_xy == (1, 3)
    troop = [frame(0, [0, 1, 2, 3], 5), frame(500, [-1, 1, 2, 3], 2)]
    (t,) = inf.infer(troop, [tap_at(200, 1, 3)], ARENA).labels
    assert t.kind == "play" and t.action_zone_xy is None and "rejected" in t.note


def test_rejected_tap_after_a_valid_one_keeps_the_valid_zone():
    frames = [frame(0, [0, 1, 2, 3], 5), frame(500, [-1, 1, 2, 3], 2)]
    (t,) = inf.infer(frames, [tap_at(100, 6, 2), tap_at(300, 1, 3)], ARENA).labels
    assert t.action_zone_xy == (6, 2) and t.note.endswith("; tap")


def test_hand_card_tap_outside_arena_is_ignored():
    arena = (0.0, 0.1, 1.0, 0.7)
    frames = [frame(0, [0, 1, 2, 3], 6), frame(500, [-1, 1, 2, 3], 3)]
    hand_tap, arena_tap = inf.Tap(100, 0.3, 0.9), inf.Tap(300, 0.55, 0.65)
    (play,) = inf.infer(frames, [hand_tap, arena_tap], arena).labels
    assert play.action_zone_xy == inf.tap_to_zone(arena_tap, arena) == (7, 6)
    assert inf.tap_to_zone(hand_tap, arena) is None


def test_tap_outside_time_window_is_not_used():
    frames = [frame(0, [0, 1, 2, 3], 6), frame(500, [-1, 1, 2, 3], 3)]
    (play,) = inf.infer(frames, [tap_at(2000, 6, 5)], ARENA).labels
    assert play.action_zone_xy is None


def test_late_elixir_drop_within_one_second_counts():
    # real phone pattern: the card leaves the hand one tick before the elixir bar drops
    frames = [frame(0, [0, 1, 2, 3], 3), frame(500, [-1, 1, 2, 3], 3), frame(1000, [-1, 1, 2, 3], 0)]
    assert inf.infer(frames).labels[0].kind == "play"
    too_late = [frame(0, [0, 1, 2, 3], 3), frame(500, [-1, 1, 2, 3], 3), frame(1000, [-1, 1, 2, 3], 3), frame(1600, [-1, 1, 2, 3], 0)]
    assert inf.infer(too_late).labels[0].kind == "wait"


def test_misread_slot_without_elixir_drop_is_not_a_play():
    frames = [frame(0, [0, 1, 2, 3], 6, next_card=4), frame(500, [-1, 1, 2, 3], 6)]
    assert inf.infer(frames).labels[0].kind == "wait"


def test_refill_with_next_card_counts_without_elixir_drop():
    frames = [frame(0, [0, 1, 2, 3], 6, next_card=4), frame(500, [4, 1, 2, 3], 6)]
    (play,) = inf.infer(frames).labels
    assert play.kind == "play" and "refill" in play.note


def test_unaffordable_play_is_rejected_not_labelled():
    # the state says giant (5) is unaffordable at 4 elixir, but the hand changed anyway
    frames = [frame(0, [2, 1, 0, 3], 4, next_card=4), frame(500, [4, 1, 0, 3], 0)]
    res = inf.infer(frames)
    assert res.labels == [] and res.rejected[0]["reason"].startswith("slot masked illegal")


def test_no_label_across_a_gap_between_segments():
    frames = [frame(0, [0, 1, 2, 3], 6), frame(5000, [-1, 1, 2, 3], 3)]
    assert inf.infer(frames).labels == []


def test_two_plays_in_one_tick_keep_one_and_report_the_other():
    frames = [frame(0, [0, 1, 2, 3], 10), frame(500, [-1, -1, 2, 3], 4)]
    res = inf.infer(frames)
    assert res.labels[0].action_card_slot == 1 and res.rejected[0]["reason"] == "second play in one tick"


def test_each_tap_is_used_once():
    frames = [frame(0, [0, 1, 2, 3], 10), frame(500, [-1, 1, 2, 3], 7), frame(1000, [-1, -1, 2, 3], 4)]
    res = inf.infer(frames, [tap_at(400, 5, 5)], ARENA)
    assert [l.action_zone_xy for l in res.labels] == [(5, 5), None]


def test_tap_to_zone_matches_executor_mapping():
    arena = inf.load_arena()
    x0, y0, x1, y1 = arena
    for row, col in [(0, 0), (4, 6), (7, 11)]:
        tap = inf.Tap(0, x0 + (x1 - x0) * (col + 0.5) / 12, y0 + (y1 - y0) * (row + 0.5) / 8)  # adb_executor.taps()
        assert inf.tap_to_zone(tap, arena) == (row, col)


def test_cli_writes_labels(tmp_path, capsys):
    states = tmp_path / "s.jsonl"
    frames = [frame(0, [0, 1, 2, 3], 6), frame(500, [-1, 1, 2, 3], 3), frame(1000, [-1, 1, 2, 3], 3)]
    states.write_text("".join(json.dumps(v.encode_state_message(f)) + "\n" for f in frames))
    taps = tmp_path / "t.jsonl"
    x0, y0, x1, y1 = inf.load_arena()  # the CLI maps taps through vision/calibration.json
    taps.write_text(json.dumps({"timestamp_ms": 200, "x": x0 + (x1 - x0) * 5.5 / 12, "y": y0 + (y1 - y0) * 6.5 / 8}) + "\n")
    out = tmp_path / "labels.jsonl"
    inf.main([str(states), "--taps", str(taps), "--out", str(out)])
    counts = json.loads(capsys.readouterr().out)
    assert counts["plays"] == 1 and counts["waits"] == 1
    first = json.loads(out.read_text().splitlines()[0])
    assert first["action_card_slot"] == 1 and isinstance(first["action_zone_xy"], list)


@pytest.mark.skipif(not REAL_STATES.exists(), reason="real phone states not in this checkout")
def test_real_phone_states():
    frames = inf.load_states(REAL_STATES, stamp=v.SCHEMA_VERSION)
    assert len(frames) == 180
    res = inf.infer(frames)
    for lab in res.labels:  # every label's card slot is legal in its own decision state
        assert frames[lab.index].legal_card_mask[lab.action_card_slot] == 1
    # 178 labels: lines 109 and 180 end their match and have no successor
    assert len(res.labels) == 178 and {108, 179}.isdisjoint(l.index for l in res.labels)
    plays = [(l.index, l.action_card_slot, l.card_id) for l in res.labels if l.kind == "play"]
    # Only knight and valkyrie were in the locked deck for this recording; the knight left slot 0 at
    # frame 53 (vision/test_state_extractor.py ground truth), so the decision state is 52.
    assert plays == [(52, 1, 0)]
    assert all(l.action_zone_xy is None for l in res.labels)  # no tap log was recorded
