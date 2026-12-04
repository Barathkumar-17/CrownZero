"""Fake phone recordings in the vision/state_extractor.py live layout, for tests only.

    write_fake_human_match(dir) -> dir/states.npz + dir/taps.jsonl

NOT game data. The states follow contracts/state_schema.json v1.1.0 (every frame passes
contracts.validators.encode_state_message) and the hand cycles through the deck like a real
match: every few frames one affordable card is played, elixir drops by its cost and the next
card takes the slot. Each play has a finger lift on the hand card (below the arena) and one in
the arena between the two states, at the centre of the target tile mapped through the arena box
in vision/calibration.json. Troops go to the bottom tactical rows 4..7, spells to the enemy half.
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.validators import (  # noqa: E402
    CARD_COSTS, DECISION_HZ, G_DOUBLE, G_ELAPSED, G_ELIXIR, G_HAND_COSTS, G_HAND_IDS, G_KING_HP,
    G_NEXT_CARD, G_OVERTIME, G_TIME, GLOBAL_SHAPE, NUM_CARDS, SPELL_IDS, TILE_MASK_SHAPE, TROOP_ROWS,
    StateFrame, encode_state_message, expected_card_mask, mock_state_frame,
)
from data.state_action_inferrer import load_arena  # noqa: E402

T0_MS = 1_750_000_000_000  # host-clock style timestamps, like the tap logger writes
PERIOD_MS = 1000 // DECISION_HZ
PLAY_EVERY = 6  # one play between frames i and i+1 whenever i % PLAY_EVERY == 3
HAND_TAP_Y = 0.9  # below the arena box: a finger lift on a hand card


def _zone_tap(row: int, col: int, arena) -> tuple[float, float]:
    x0, y0, x1, y1 = arena
    rows, cols = TILE_MASK_SHAPE
    return x0 + (col + 0.5) / cols * (x1 - x0), y0 + (row + 0.5) / rows * (y1 - y0)


def write_fake_human_match(dir: str | Path, T: int = 40, seed: int = 0, with_taps: bool = True) -> Path:
    """Write states.npz (+ taps.jsonl) for a T-frame fake match into ``dir`` and return ``dir``."""
    if T < 1:
        raise ValueError(f"T must be >= 1, got {T}")
    out = Path(dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    arena = load_arena()

    queue = deque(int(c) for c in rng.permutation(NUM_CARDS))
    hand = [queue.popleft() for _ in range(4)]
    elixir, last_play_ms = 5, None
    rows, taps = [], []
    for i in range(T):
        ts = T0_MS + i * PERIOD_MS
        base = mock_state_frame(i, seed)
        g = np.zeros(GLOBAL_SHAPE, dtype=np.float32)
        g[G_ELIXIR] = elixir / 10
        g[G_TIME] = min(1.0, i * PERIOD_MS / 1000 / 180)
        g[G_DOUBLE] = g[G_OVERTIME] = 0.0
        g[G_HAND_IDS] = hand
        g[G_HAND_COSTS] = [CARD_COSTS[c] / 10 for c in hand]
        g[G_NEXT_CARD] = queue[0]
        g[G_KING_HP] = base.global_vector[G_KING_HP]
        g[G_ELAPSED] = 1.0 if last_play_ms is None else min(1.0, (ts - last_play_ms) / 1000 / 10)
        frame = StateFrame(ts, "usb_phone", base.spatial_grid, g, expected_card_mask(g), base.legal_tile_mask)
        encode_state_message(frame)  # raises ContractError if the fake state breaks the contract
        rows.append(frame)

        if i % PLAY_EVERY == 3 and i + 1 < T:
            affordable = [s for s, c in enumerate(hand) if CARD_COSTS[c] <= elixir]
            if affordable:
                slot = affordable[int(rng.integers(len(affordable)))]
                card = hand[slot]
                if card in SPELL_IDS:
                    row = int(rng.integers(0, TROOP_ROWS.start))
                else:
                    row = int(rng.integers(TROOP_ROWS.start, TROOP_ROWS.stop))
                col = int(rng.integers(TILE_MASK_SHAPE[1]))
                elixir -= CARD_COSTS[card]
                hand[slot] = queue.popleft()
                queue.append(card)
                last_play_ms = ts + PERIOD_MS // 2
                taps.append({"timestamp_ms": ts + PERIOD_MS // 5, "x": round((slot + 1.5) / 6, 4), "y": HAND_TAP_Y})
                x, y = _zone_tap(row, col, arena)
                taps.append({"timestamp_ms": last_play_ms, "x": round(x, 4), "y": round(y, 4)})
                continue
        if i % 2 == 1:
            elixir = min(10, elixir + 1)

    np.savez_compressed(
        out / "states.npz",
        spatial_grid=np.stack([f.spatial_grid for f in rows]).astype(np.float32),
        global_vector=np.stack([f.global_vector for f in rows]).astype(np.float32),
        legal_card_mask=np.stack([f.legal_card_mask for f in rows]).astype(np.uint8),
        legal_tile_mask=np.stack([f.legal_tile_mask for f in rows]).astype(np.uint8),
        timestamps=np.array([f.timestamp_ms for f in rows], dtype=np.int64),
    )
    if with_taps:
        (out / "taps.jsonl").write_text("".join(json.dumps(t) + "\n" for t in taps), encoding="utf-8")
    return out
