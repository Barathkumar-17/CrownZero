# navin_tc_01

- One real Training Camp match on the phone, 167 s, recorded with `vision/state_extractor.py live` and the tap logger.
- `states.npz`: 310 states, all passing the contract checks. `taps.jsonl`: 47 finger taps (x, y as 0-1 screen fractions).
- `data.real_matches` (on dev) builds it into 296 frames: 14 card plays, 282 waits.
- Win label unknown (0.5): no `result.json`.
- Enemy elixir is a placeholder (0.5): it can't be seen on the phone.
- Troop channels come from the badge detection in #41. Our own undamaged units have no badge, so they're not seen.
- The hand showed a Mini P.E.K.K.A., which is outside the locked 8-card deck.
