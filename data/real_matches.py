"""Recorded matches -> behavioural-cloning .npz files in the DATA_FORMAT.md layout.

    python -m data.real_matches [--human DIR] [--yt DIR] [--out DIR]

Sources (defaults under data/dataset_store/):
- human_matches/: every subfolder holding states.npz is one match recorded with
  `python vision/state_extractor.py live OUT_DIR`; it also needs the taps.jsonl that
  vision/tap_logger.py writes during the recording. Other entries (.gitkeep, ...) are skipped.
- yt_frames/manifest.json: a JSON list of {"match": "<folder name>", "source_url": "..."}
  ("source_url" optional). Each listed folder needs the same states.npz + taps.jsonl; folders
  not in the manifest are ignored.

Per match:
- Every states.npz row is checked against contracts/state_schema.json v1.1.0 with
  contracts.validators (tensor validators + card/tile mask consistency); a bad row raises
  ContractError naming the file and row.
- Labels come from data.tap_labels.label_frames; only frames it marks keep are written.
- spatial stacks SCHEMA["frame_stack"] (4) frames, oldest first. At the match start and after a
  timestamp gap > data.state_action_inferrer.MAX_GAP_MS (or a step back in time) the first frame
  of the new segment is repeated, as serve/policy_server.py does for a new match.
- A kept frame whose label is illegal (card_mask false for the slot, or a troop on a tile
  zone_mask forbids) is dropped with a warning on stderr, not raised: on real recordings this
  comes from misread elixir or hand ids, and one bad frame should not discard the match.
- win_label: result.json {"win": true|false} in the match folder when present. Otherwise from
  the last frame's tower HP (global_vector 13..18): more enemy towers at 0 than ally towers ->
  1.0, fewer -> 0.0, equal -> 0.5 (unknown, e.g. a draw or a recording cut before the end).
- enemy_elixir: 0.5 on every frame. PLACEHOLDER: enemy elixir is not visible on the phone, so
  there is no label; the real-data trainer config must give this head weight 0.
- match_id: 0-d string array "<source>_<match>", also the file name (<out>/<source>_<match>.npz).
  A recording whose states.npz is byte-identical (sha256) to another is built once: human
  before yt, then by match name; the copy is skipped with a stderr warning.
  After a build, every human_*.npz / yt_*.npz in out_dir that the build did not write is deleted
  (one stderr line each), so a renamed or deleted recording leaves no stale copy behind.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from contracts.validators import (  # noqa: E402
    CARD_MASK_SHAPE, G_HAND_IDS, SCHEMA, SPELL_IDS, TILE_MASK_SHAPE, ContractError, StateFrame,
    check_card_mask_consistency, check_tile_mask_consistency, validate_global_vector,
    validate_legal_card_mask, validate_legal_tile_mask, validate_spatial_grid,
)
from data.state_action_inferrer import MAX_GAP_MS  # noqa: E402
from data.tap_labels import FrameLabels, label_frames, load_tap_log  # noqa: E402,F401

STORE = REPO_ROOT / "data" / "dataset_store"
FRAME_STACK: int = SCHEMA["frame_stack"]
NUM_ZONES = TILE_MASK_SHAPE[0] * TILE_MASK_SHAPE[1]
STATE_ARRAYS = ("spatial_grid", "global_vector", "legal_card_mask", "legal_tile_mask", "timestamps")
ENEMY_ELIXIR_PLACEHOLDER = 0.5  # not observable on the phone; weight 0 in the real-data config
G_ALLY_TOWERS, G_ENEMY_TOWERS = slice(13, 16), slice(16, 19)
RECORD_CMD = "python vision/state_extractor.py live OUT_DIR"
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
STATES_HELP = ("states.npz (written by `python vision/state_extractor.py live|replay`: "
               "spatial_grid, global_vector, legal_card_mask, legal_tile_mask, timestamps)")
TAPS_HELP = ("taps.jsonl (one {\"timestamp_ms\", \"x\", \"y\"} finger lift per line, screen fractions; "
             "vision/tap_logger.py writes it during `state_extractor.py live`, for YouTube matches "
             "it is derived from data/action_inferrer.py tap marks)")


class EmptyDataError(ValueError):
    """No recorded match (or no kept frame) to build training files from."""


def _warn(msg: str) -> None:
    print(f"[real_matches] WARNING {msg}", file=sys.stderr, flush=True)


def _check_name(name: str, folder: Path) -> None:
    if not NAME_RE.fullmatch(name) or "__" in name:
        raise ValueError(f"{folder}: match name {name!r} must be letters, digits, '.', '_' or '-' "
                         f"without '__' (it becomes the output file name)")


def find_matches(human_dir: str | Path, yt_dir: str | Path) -> list[tuple[str, str, Path]]:
    """(source, match name, folder) for every recording, human first, each sorted by name."""
    found = []
    human_dir, yt_dir = Path(human_dir), Path(yt_dir)
    if human_dir.is_dir():
        for d in sorted(p for p in human_dir.iterdir() if p.is_dir()):
            if not (d / "states.npz").is_file():
                continue
            if not (d / "taps.jsonl").is_file():
                raise FileNotFoundError(f"{d}: has states.npz but no {TAPS_HELP}. Without it the match has no "
                                        f"zone labels; it is missing when the tap logger could not start "
                                        f"(adb getevent), so re-record the match.")
            _check_name(d.name, d)
            found.append(("human", d.name, d))
    manifest = yt_dir / "manifest.json"
    if manifest.is_file():
        try:
            entries = json.loads(manifest.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise ValueError(f"{manifest}: invalid JSON ({e})") from e
        if not isinstance(entries, list) or not all(isinstance(e, dict) and isinstance(e.get("match"), str)
                                                    for e in entries):
            raise ValueError(f'{manifest}: expected a JSON list of {{"match": "<folder>", "source_url": "..."}}')
        names = [e["match"] for e in entries]
        if len(set(names)) != len(names):
            raise ValueError(f"{manifest}: a match is listed twice")
        for name in names:
            d = yt_dir / name
            _check_name(name, d)
            for f, help_ in (("states.npz", STATES_HELP), ("taps.jsonl", TAPS_HELP)):
                if not (d / f).is_file():
                    raise FileNotFoundError(f"{d}: listed in {manifest} but has no {help_}")
            found.append(("yt", name, d))
    return found


def load_states(path: str | Path) -> list[StateFrame]:
    """states.npz -> StateFrames; every row must pass schema v1.1.0 (ContractError names the row)."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
    except Exception as e:  # noqa: BLE001
        raise ContractError(f"{path}: cannot read .npz ({e})") from e
    missing = [k for k in STATE_ARRAYS if k not in arrays]
    if missing:
        raise ContractError(f"{path}: missing arrays {missing}")
    T = len(arrays["timestamps"])
    if T == 0 or any(arrays[k].ndim == 0 or len(arrays[k]) != T for k in STATE_ARRAYS):
        raise ContractError(f"{path}: arrays need the same T > 0 rows, got "
                            f"{ {k: arrays[k].shape for k in STATE_ARRAYS} }")
    ts = arrays["timestamps"]
    if ts.ndim != 1 or not np.issubdtype(ts.dtype, np.number) or not np.isfinite(ts).all() \
            or (ts != np.round(ts)).any() or ts.min() < 0:
        raise ContractError(f"{path}: timestamps must be [T] non-negative whole milliseconds")
    frames = []
    for i in range(T):
        try:
            grid = validate_spatial_grid(arrays["spatial_grid"][i])
            gvec = validate_global_vector(arrays["global_vector"][i])
            card = validate_legal_card_mask(arrays["legal_card_mask"][i])
            tile = validate_legal_tile_mask(arrays["legal_tile_mask"][i])
            check_card_mask_consistency(card, gvec)
            check_tile_mask_consistency(tile, grid)
        except ContractError as e:
            raise ContractError(f"{path}: row {i} (timestamp_ms {int(ts[i])}): {e}") from e
        frames.append(StateFrame(int(ts[i]), "usb_phone", grid, gvec, card, tile))
    return frames


def stack_frames(frames: Sequence[StateFrame]) -> np.ndarray:
    """[T, 4*14, 16, 12] float32, oldest frame first. A segment (match start, or after a gap
    > MAX_GAP_MS or a step back in time) starts with its first frame repeated."""
    grids = np.stack([f.spatial_grid for f in frames]).astype(np.float32)
    T = len(frames)
    idx = np.empty((T, FRAME_STACK), dtype=np.int64)
    start = 0
    for t in range(T):
        if t and not 0 <= frames[t].timestamp_ms - frames[t - 1].timestamp_ms <= MAX_GAP_MS:
            start = t
        idx[t] = [max(start, t - (FRAME_STACK - 1 - k)) for k in range(FRAME_STACK)]
    return grids[idx].reshape(T, FRAME_STACK * grids.shape[1], *grids.shape[2:])


def win_label(frames: Sequence[StateFrame], folder: Path) -> float:
    """result.json {"win": bool} if present, else towers down on the last frame (see module doc)."""
    result = folder / "result.json"
    if result.is_file():
        try:
            win = json.loads(result.read_text(encoding="utf-8")).get("win")
        except (json.JSONDecodeError, AttributeError) as e:
            raise ValueError(f'{result}: expected {{"win": true|false}} ({e})') from e
        if not isinstance(win, bool):
            raise ValueError(f'{result}: expected {{"win": true|false}}, got win={win!r}')
        return float(win)
    g = frames[-1].global_vector
    ally_down, enemy_down = int((g[G_ALLY_TOWERS] <= 0).sum()), int((g[G_ENEMY_TOWERS] <= 0).sum())
    return 1.0 if enemy_down > ally_down else 0.0 if enemy_down < ally_down else 0.5


def legal_labels(card: np.ndarray, zone: np.ndarray, card_mask: np.ndarray, zone_mask: np.ndarray,
                 global_vec: np.ndarray) -> np.ndarray:
    """[N] bool: card_mask allows the slot, and a troop play lands on a zone_mask tile (spells: any zone)."""
    rows = np.arange(len(card))
    ok = card_mask[rows, card]
    play = card > 0
    hand = np.rint(global_vec[:, G_HAND_IDS]).astype(np.int64)
    spell = np.isin(hand[rows, np.clip(card - 1, 0, 3)], list(SPELL_IDS))
    troop_ok = zone_mask[rows, np.clip(zone, 0, NUM_ZONES - 1)]
    return ok & (~play | spell | troop_ok)


def build_match(source: str, match: str, folder: Path, out_dir: Path, arena=None) -> Path | None:
    """One match folder -> <out_dir>/<source>_<match>.npz, or None (file removed) if no frame is kept."""
    frames = load_states(folder / "states.npz")
    T = len(frames)
    labels = label_frames(frames, load_tap_log(folder / "taps.jsonl"), arena=arena)
    card = np.asarray(labels.card_label, dtype=np.int64)
    zone = np.asarray(labels.zone_label, dtype=np.int64)
    keep = np.asarray(labels.keep, dtype=bool)
    if card.shape != (T,) or zone.shape != (T,) or keep.shape != (T,):
        raise ValueError(f"{folder}: label_frames returned shapes {card.shape}/{zone.shape}/{keep.shape}, expected ({T},)")
    if card.min() < 0 or card.max() >= CARD_MASK_SHAPE[0]:
        raise ValueError(f"{folder}: card_label outside 0..{CARD_MASK_SHAPE[0] - 1}")
    zone = np.where(card > 0, zone, 0)
    if zone.min() < 0 or zone.max() >= NUM_ZONES:
        raise ValueError(f"{folder}: zone_label outside 0..{NUM_ZONES - 1} on a play frame")

    spatial = stack_frames(frames)
    global_vec = np.stack([f.global_vector for f in frames]).astype(np.float32)
    card_mask = np.stack([f.legal_card_mask for f in frames]).astype(bool)
    zone_mask = np.stack([f.legal_tile_mask.reshape(NUM_ZONES) for f in frames]).astype(bool)
    legal = legal_labels(card, zone, card_mask, zone_mask, global_vec)
    illegal = keep & ~legal
    if illegal.any():
        _warn(f"{folder}: dropped {int(illegal.sum())} kept frame(s) with an illegal label, "
              f"first at row {int(np.flatnonzero(illegal)[0])}")
    keep = keep & legal

    match_id = f"{source}_{match}"
    out = Path(out_dir) / f"{match_id}.npz"
    n = int(keep.sum())
    if n == 0:
        _warn(f"{folder}: no frame kept, {out.name} not written")
        out.unlink(missing_ok=True)
        return None
    np.savez_compressed(
        out,
        spatial=spatial[keep], global_vec=global_vec[keep], card_label=card[keep], zone_label=zone[keep],
        card_mask=card_mask[keep], zone_mask=zone_mask[keep],
        win_label=np.full(n, win_label(frames, folder), dtype=np.float32),
        enemy_elixir=np.full(n, ENEMY_ELIXIR_PLACEHOLDER, dtype=np.float32),
        match_id=np.array(match_id),
    )
    return out


def dedupe(matches: Sequence[tuple[str, str, Path]]) -> list[tuple[str, str, Path]]:
    """Drop recordings whose states.npz is byte-identical (sha256) to an earlier one, in a fixed
    order: human before yt, then by match name. Each skipped copy gets a stderr warning."""
    seen: dict[str, Path] = {}
    out = []
    for src, name, d in sorted(matches, key=lambda m: (m[0] != "human", m[1])):
        digest = hashlib.sha256((d / "states.npz").read_bytes()).hexdigest()
        if digest in seen:
            _warn(f"{d}: states.npz is identical to {seen[digest]}, skipped as a duplicate recording")
            continue
        seen[digest] = d
        out.append((src, name, d))
    return out


def remove_stale(out_dir: Path, written: Sequence[Path]) -> None:
    """Delete human_*.npz / yt_*.npz in out_dir that this run did not write (renamed or deleted
    recordings), so one match never sits under two match_ids. Other files (synthetic_*.npz) stay."""
    keep = {Path(p).resolve() for p in written}
    for pattern in ("human_*.npz", "yt_*.npz"):
        for p in sorted(out_dir.glob(pattern)):
            if p.resolve() not in keep:
                p.unlink()
                print(f"[real_matches] removed stale {p}", file=sys.stderr, flush=True)


def build_processed(human_dir: str | Path, yt_dir: str | Path, out_dir: str | Path, arena=None) -> list[Path]:
    """Build one .npz per recorded match into out_dir; returns the written paths."""
    matches = find_matches(human_dir, yt_dir)
    if not matches:
        raise EmptyDataError(
            f"no recorded matches: {human_dir} has no match folder with states.npz + taps.jsonl and "
            f"{yt_dir} has no manifest.json listing match folders (they hold no recordings, e.g. only "
            f".gitkeep). Record a match with `{RECORD_CMD}` using a new folder inside {human_dir} as OUT_DIR.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [p for src, name, d in dedupe(matches) if (p := build_match(src, name, d, out_dir, arena)) is not None]
    remove_stale(out_dir, written)
    if not written:
        raise EmptyDataError(f"{len(matches)} recorded match(es) found but no frame was kept by the labeller; "
                             f"nothing written to {out_dir}")
    return written


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--human", default=str(STORE / "human_matches"))
    p.add_argument("--yt", default=str(STORE / "yt_frames"))
    p.add_argument("--out", default=str(STORE / "processed"))
    a = p.parse_args(argv)
    try:
        paths = build_processed(a.human, a.yt, a.out)
    except EmptyDataError as e:
        sys.exit(str(e))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
