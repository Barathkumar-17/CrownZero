"""Per-frame behavioural-cloning labels (card head + zone head) from canonical states and a tap log.

Input 1, states: a sequence of contracts.validators.StateFrame (e.g. data.state_action_inferrer.load_states
on the states.jsonl that `python vision/state_extractor.py live OUT` writes).

Input 2, tap log: OUT/taps.jsonl, written by vision/tap_logger.py (TapLogger), which `state_extractor live`
starts by itself next to states.jsonl. One JSON object per line:

    {"timestamp_ms": 1733312345678, "x": 0.5123, "y": 0.6411}

- timestamp_ms: int, host wall clock in milliseconds (int(time.time() * 1000)) when the finger-lift event
  reached the host. State timestamp_ms in live recordings uses the same host clock (vision/phone_capture.py),
  so the two are directly comparable; state_action_inferrer.TAP_SLACK_MS (250 ms) absorbs the skew.
- x, y: float screen fractions in 0..1 (4 decimals), origin top-left, x to the right, y down: where a finger
  was lifted (a card lands where the finger is lifted, tapped or dragged). Taps injected with
  `adb shell input tap` are not logged. Hand-card taps are logged too and are ignored (outside the arena).
Lines may be in any order; load_tap_log sorts them by timestamp_ms. Blank lines are skipped.

Arena mapping: a tap inside the arena box of vision/calibration.json ("arena": [x0, y0, x1, y1], screen
fractions) maps to the 8x12 tactical cell row = int((y - y0) / (y1 - y0) * 8), col = int((x - x0) / (x1 - x0)
* 12), the inverse of vision/adb_executor.taps() (which taps the centre of [row, col]). This is
state_action_inferrer.tap_to_zone; `arena` overrides the calibration box (tests use (0, 0, 1, 1)).

Output, FrameLabels, one entry per input frame (T = len(frames)):
- card_label int64 [T]: 0 = wait, 1..4 = hand slot 0..3 (head-1 index, Label.action_card_slot).
- zone_label int64 [T]: row * 12 + col on plays, 0 on waits (DATA_FORMAT.md).
- keep bool [T]: True only where the label is trustworthy. Labels come from state_action_inferrer.infer:
    wait label                     -> card 0, zone 0, keep True
    play label with a known zone   -> card = slot, zone = row * 12 + col, keep True
    play label with zone None      -> keep False (no arena tap matched, or every tap was illegal: the zone
                                      head has no target, and calling it a wait would be wrong)
    no label                       -> keep False (last frame of a segment, rejected plays such as a second
                                      play in one tick or a slot masked illegal)
  Frames with keep False carry card 0, zone 0 and must be dropped from BC training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from data.state_action_inferrer import Tap, infer, load_taps
from contracts.validators import StateFrame, TILE_MASK_SHAPE

ZONE_COLS = TILE_MASK_SHAPE[1]  # 12


@dataclass(frozen=True)
class FrameLabels:
    card_label: np.ndarray  # int64 [T], 0 = wait, 1..4 = hand slot (head-1 index)
    zone_label: np.ndarray  # int64 [T], row * 12 + col on plays, 0 on waits
    keep: np.ndarray        # bool [T], False = no trustworthy label for this frame (drop it from BC)


def load_tap_log(path: Path | str) -> list[Tap]:
    """Read a taps.jsonl tap log (see module docstring), sorted by timestamp_ms."""
    return load_taps(path)


def label_frames(frames: Sequence[StateFrame], taps: Sequence[Tap],
                 arena: Sequence[float] | None = None) -> FrameLabels:
    """Per-frame card/zone labels and keep mask; ``arena`` defaults to vision/calibration.json."""
    n = len(frames)
    card = np.zeros(n, dtype=np.int64)
    zone = np.zeros(n, dtype=np.int64)
    keep = np.zeros(n, dtype=bool)
    for label in infer(frames, taps, arena).labels:
        i = label.index
        if label.kind == "wait":
            keep[i] = True
        elif label.action_zone_xy is not None:
            row, col = label.action_zone_xy
            card[i], zone[i], keep[i] = label.action_card_slot, row * ZONE_COLS + col, True
    return FrameLabels(card, zone, keep)
