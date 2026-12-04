"""Canonical states (+ optional tap log) -> (state, action) labels for behavioural cloning.

    python -m data.state_action_inferrer STATES.jsonl [--taps TAPS.jsonl] [--stamp 1.1.0] [--out LABELS.jsonl]

Card slot: from the hand and elixir change between two consecutive states. A play of hand slot i
between state a and state b means slot i held a known card k in a, holds something else in b, and
either elixir dropped by about k's cost within PLAY_WINDOW_MS of b (the phone shows the hand change
up to a tick before the elixir bar) or the slot now holds a's next card. The label goes on
state a (the decision state) as action_card_slot = i + 1 (head-1 index; 0 = wait).

Zone: never guessed from the grid (troop channels are empty in real phone states). It comes from a
separate tap input: one JSON object per line, {"timestamp_ms": int, "x": float, "y": float}, with x, y
as screen fractions (0..1, origin top-left). Sources: the executor's tap log, or the tap detector
(PR #4) after dividing its tap_x / tap_y pixels by the frame width / height. A tap is mapped to
[row, col] through the arena box in vision/calibration.json, the inverse of vision/adb_executor.taps().
A play with no matching arena tap keeps action_zone_xy = None.

Every label is checked with contracts.validators.validate_action_for_state before it is kept.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.validators import (  # noqa: E402
    CARD_COSTS, G_ELIXIR, G_HAND_IDS, G_NEXT_CARD, SCHEMA_VERSION, TILE_MASK_SHAPE,
    ContractError, StateFrame, validate_action_for_state, validate_state_message,
)

CALIBRATION_PATH = REPO_ROOT / "vision" / "calibration.json"
MAX_GAP_MS = 1000  # 2 Hz states; a longer gap (dropped frames, next match) starts a new segment
ELIXIR_TOL = 1  # elixir is read as whole units; allow one unit of regen or rounding
TAP_SLACK_MS = 250  # clock skew allowed between the tap log and state timestamps
PLAY_WINDOW_MS = 1000  # hand-slot change and elixir drop must fall within 1.0 s (AGENT_MASTER_SPEC section 4)


@dataclass(frozen=True)
class Tap:
    timestamp_ms: int
    x: float  # screen fraction, 0 = left
    y: float  # screen fraction, 0 = top


@dataclass(frozen=True)
class Label:
    index: int  # position of the decision state in the input
    timestamp_ms: int
    kind: str  # "play" | "wait"
    action_card_slot: int  # head-1 index: 0 = wait, 1-4 = hand slots 0-3
    action_zone_xy: tuple[int, int] | None  # [row, col]; None = wait, or play with no matching tap
    card_id: int | None = None
    note: str = ""


@dataclass
class Result:
    labels: list[Label] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)  # plays seen but not labelled, with the reason

    def counts(self) -> dict:
        c = collections.Counter(l.kind for l in self.labels)
        plays = [l for l in self.labels if l.kind == "play"]
        return {
            "labels": len(self.labels), "plays": c["play"], "waits": c["wait"],
            "plays_with_zone": sum(l.action_zone_xy is not None for l in plays),
            "plays_without_zone": sum(l.action_zone_xy is None for l in plays),
            "rejected": dict(collections.Counter(r["reason"] for r in self.rejected)),
        }


def load_arena(path: Path = CALIBRATION_PATH) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = json.loads(Path(path).read_text(encoding="utf-8"))["arena"]
    return float(x0), float(y0), float(x1), float(y1)


def tap_to_zone(tap: Tap, arena: Sequence[float]) -> tuple[int, int] | None:
    """Screen-fraction tap -> tactical [row, col], or None outside the arena (e.g. a hand-card tap)."""
    x0, y0, x1, y1 = arena
    if not (x0 <= tap.x < x1 and y0 <= tap.y < y1):
        return None
    rows, cols = TILE_MASK_SHAPE
    return int((tap.y - y0) / (y1 - y0) * rows), int((tap.x - x0) / (x1 - x0) * cols)


def load_states(path: Path | str, stamp: str | None = None) -> list[StateFrame]:
    """Read vision_to_policy JSONL; ``stamp`` overrides schema_version (e.g. old 1.0.0 recordings)."""
    frames = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        msg = json.loads(line)
        if stamp is not None:
            msg["schema_version"] = stamp
        try:
            frames.append(validate_state_message(msg))
        except ContractError as e:
            raise ContractError(f"{path}:{n}: {e}") from e
    return frames


def load_taps(path: Path | str) -> list[Tap]:
    rows = (json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip())
    return sorted((Tap(int(r["timestamp_ms"]), float(r["x"]), float(r["y"])) for r in rows), key=lambda t: t.timestamp_ms)


def detect_plays(a: StateFrame, b: StateFrame, later: Sequence[StateFrame] = ()) -> list[tuple[int, int, str]]:
    """Hand slots played between consecutive states a -> b, as (slot 0-3, card id, evidence).

    ``later`` are the states after b within PLAY_WINDOW_MS, used only for a late elixir drop.
    """
    ids_a = a.global_vector[G_HAND_IDS].astype(int)
    ids_b = b.global_vector[G_HAND_IDS].astype(int)
    elixir_a = round(float(a.global_vector[G_ELIXIR]) * 10)
    elixir_b = min(round(float(f.global_vector[G_ELIXIR]) * 10) for f in (b, *later))
    next_a = int(a.global_vector[G_NEXT_CARD])
    plays = []
    for slot, (k, now) in enumerate(zip(ids_a, ids_b)):
        if k < 0 or now == k:
            continue
        paid = elixir_b <= elixir_a - CARD_COSTS[int(k)] + ELIXIR_TOL
        refilled = next_a >= 0 and now == next_a
        if paid or refilled:
            plays.append((slot, int(k), "+".join(e for e, ok in (("elixir", paid), ("refill", refilled)) if ok)))
    return plays


def infer(frames: Sequence[StateFrame], taps: Iterable[Tap] = (), arena: Sequence[float] | None = None) -> Result:
    taps = sorted(taps, key=lambda t: t.timestamp_ms)
    if taps and arena is None:
        arena = load_arena()
    used: set[int] = set()
    out = Result()
    for i in range(len(frames) - 1):
        a, b = frames[i], frames[i + 1]
        if not 0 < b.timestamp_ms - a.timestamp_ms <= MAX_GAP_MS:
            continue  # segment boundary: a's outcome is unknown, so it gets no label
        later = []
        for f in frames[i + 2:]:
            prev = later[-1] if later else b
            if not 0 < f.timestamp_ms - prev.timestamp_ms <= MAX_GAP_MS or f.timestamp_ms - b.timestamp_ms > PLAY_WINDOW_MS:
                break
            later.append(f)
        plays = detect_plays(a, b, later)
        if not plays:
            out.labels.append(Label(i, a.timestamp_ms, "wait", 0, None))
            continue
        for extra in plays[1:]:
            out.rejected.append({"index": i, "slot": extra[0] + 1, "card_id": extra[1], "reason": "second play in one tick"})
        slot, card, evidence = plays[0]
        head1 = slot + 1
        if not a.legal_card_mask[head1]:  # e.g. elixir read late: the state says the card was unaffordable
            out.rejected.append({"index": i, "slot": head1, "card_id": card, "reason": "slot masked illegal in decision state"})
            continue
        zone, note = None, f"{evidence}; no arena tap"
        for j, t in enumerate(taps):
            if j in used or not a.timestamp_ms - TAP_SLACK_MS < t.timestamp_ms <= b.timestamp_ms + TAP_SLACK_MS:
                continue
            z = tap_to_zone(t, arena)
            if z is None:
                continue
            try:
                validate_action_for_state(head1, list(z), a)
            except ContractError as e:
                if zone is None:
                    note = f"{evidence}; tap {list(z)} rejected: {e}"
                used.add(j)
                continue
            zone, note = z, f"{evidence}; tap"
            used.add(j)
        out.labels.append(Label(i, a.timestamp_ms, "play", head1, zone, card, note))
    return out


def label_record(label: Label) -> dict:
    d = asdict(label)
    d["action_zone_xy"] = list(label.action_zone_xy) if label.action_zone_xy is not None else None
    return d


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("states", type=Path, help="vision_to_policy JSONL")
    p.add_argument("--taps", type=Path, help="tap log JSONL: timestamp_ms, x, y (screen fractions)")
    p.add_argument("--stamp", help=f"override schema_version before validation (current: {SCHEMA_VERSION})")
    p.add_argument("--out", type=Path, help="write one label per line here")
    args = p.parse_args(argv)
    frames = load_states(args.states, args.stamp)
    result = infer(frames, load_taps(args.taps) if args.taps else ())
    if args.out:
        args.out.write_text("".join(json.dumps(label_record(l)) + "\n" for l in result.labels), encoding="utf-8")
    print(json.dumps({"states": len(frames), **result.counts()}, indent=1))


if __name__ == "__main__":
    main()
