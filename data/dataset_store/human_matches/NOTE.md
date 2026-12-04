# Human Training Camp matches (navin_tc_01 to navin_tc_05)

Five real Training Camp matches on the phone, recorded with `vision/state_extractor.py live` and the tap logger. Each folder holds `states.npz` and `taps.jsonl`; every state passed the contract checks.

| Match | Length | States | Taps | Frames built | Card plays |
|---|---|---|---|---|---|
| navin_tc_01 | 167 s | 310 | 47 | 296 | 14 |
| navin_tc_02 | 163 s | 307 | 49 | 296 | 18 |
| navin_tc_03 | 170 s | 331 | 55 | 296 | 18 |
| navin_tc_04 | 168 s | 310 | 66 | 296 | 16 |
| navin_tc_05 | 49 s, ended early | 98 | 13 | 96 | 2 |

"Frames built" and "card plays" come from `data.real_matches` (on dev): 1,280 frames in all, 68 of them card plays.

Limits:
- **Win label unknown (0.5):** no `result.json` in any folder.
- **Enemy elixir is a placeholder (0.5):** it can't be seen on the phone.
- **Troop channels:** these come from the badge detection in #41. Our own undamaged units have no badge, so they aren't seen.
- **Deck:** the phone's deck has Mini P.E.K.K.A. where the locked deck has Valkyrie. Valkyrie never appears in any match.
