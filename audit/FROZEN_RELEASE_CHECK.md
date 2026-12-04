# Frozen release check: stable_release/v4-frozen vs current schema

Status: DRAFT (part 1 of 3: schema diff). Verdict section is filled in at the end.

## Schema files and versions in the repo (branch based on main 917d4d0)

| File | version |
|---|---|
| contracts/state_schema.json (live; read by contracts/validators.py, contracts/frame_validators.py, vision/state_extractor.py, serve/*) | 1.1.0 |
| stable_release/v4-frozen/state_schema.json (copy made at freeze time) | 1.0.0 |

No other state_schema file exists. Remote branch fix/extractor-schema-1.1.0 (4c4... tip 37162af "Update the schema copy to v1.1.0") carries a
contracts/state_schema.json that is byte-identical in content to main's (empty diff), so it adds no third version.
The runtime message schema_version string comes from contracts/state_schema.json, so live messages are stamped 1.1.0.

## Field-by-field diff (frozen 1.0.0 -> current 1.1.0)

| # | Field | 1.0.0 | 1.1.0 | Changes what the model receives? |
|---|---|---|---|---|
| 1 | version | 1.0.0 | 1.1.0 | No by itself. Messages stamped 1.0.0 would be rejected by the live validator, so it is a gate, not model input. |
| 2 | deck_config.universal_archetypes | 6 names | adds "spell" | No. Metadata only. |
| 3 | spatial_grid shape | [14,16,12] | [14,16,12] | No change. |
| 4 | spatial_grid channels 0..12 | same names | same names | No change in layout. |
| 5 | channel 13 text | valid_troop_placement_mask | same, plus "1 only in grid rows 8..15" | Clarified. Training env (sim/league_env.py) also sets rows 4..7 to 1 once an enemy princess tower falls; the live extractor never does (code comment says not modelled). See note A. |
| 6 | spell_channel | absent | "none: all 14 channels in use" | No. Documentation. |
| 7 | stacked_spatial_input_shape | [56,16,12] | [56,16,12] | No change. |
| 8 | global_vector shape | [20] | [20] | No change. |
| 9 | gv[0] elixir | elixir_norm 0..1 | elixir / 10 | Clarification only (matches env). |
| 10 | gv[1] match time | match_time_norm | elapsed seconds / 180, capped 1.0 | Clarification. Live extractor follows it. |
| 11 | gv[4..7] hand ids | int 0..7 or -1 | same, "-1 for an empty slot" | Clarified. Live extractor also writes -1 for unreadable or not-in-deck cards. See note B. |
| 12 | gv[8..11] costs | cost/10 | adds "0.0 for an empty slot" | Clarification. |
| 13 | gv[12] next card | int 0..7 | adds "-1 when unreadable or not in the deck" | NEW value the model never saw in training (env always writes 0..7). |
| 14 | gv[13..18] towers | "ally_left_right_king_hp" / "enemy_left_right_king_hp" | explicit order: ally left, right, king; enemy left, right, king | Same slots, same order. Wording only. |
| 15 | gv[19] since last play | elapsed_since_last_play_norm | seconds since last play / 10, capped 1.0 | Clarification (env uses ticks_since_play / PLAY_NORM_TICKS). |
| 16 | action_spec.action_zone | absent | new block: message field action_zone_xy, order [row, col], rows 0..7, cols 0..11, troop rows 4..7, spell rows 0..7, 8x12 -> 16x12 mapping | No change to model output heads. It pins the meaning of the output (row, col). |
| 17 | head_1_card_choice | 5 choices | 5 choices + message_field action_card_slot | No change. |
| 18 | head_2 mask_rule | valid_troop_placement_mask | legal_tile_mask (troops rows 4..7 only, spells anywhere) | Same rule, renamed field. |
| 19 | legality_mask_rule | cost > elixir | adds "or slot is empty; slot 0 always legal" | Serving-side mask, not model input. |
| 20 | runtime messages schema_version | 1.0.0 | 1.1.0 | Gate only. |
| 21 | policy_to_executor_and_ui | no note | adds "_action_zone_xy: holds [row, col], not [x, y]" | No change. |

Heads (card 5, zone 96, win, enemy elixir) and tensor shapes are identical. Counting only structure, 1.0.0 and 1.1.0 agree.

Notes
- A: channel 13 live vs training differ (enemy pocket unlock). Small, only matters after a princess tower falls.
- B: see the live-pipeline findings in the test section below (filled in next commit).
