# YouTube pipeline manifest

`manifest.json` lists 26 Clash Royale videos that use the locked deck
(knight, archers, giant, musketeer, valkyrie, minions, fireball, arrows).

## How each video was checked
- **Speed:** the player's `playbackRate` was 1 and the footage plays in real time.
- **Resolution:** the highest stream YouTube offers is at least 720p. `resolution` is the short side of that stream.
- **Frames:** 12 frames per video, spread over the whole length. On every gameplay frame the hand bar and elixir bar were cropped and looked at.
- **Facecam:** none of the 26 videos has a facecam or overlay on the hand bar, elixir bar or towers.
- **Deck:** `deck_match_count` is how many of the 8 locked cards were actually seen in the hand bar. For TV Royale replays it was also read from the replay's deck line. The minimum is 6 of 8.

## Caveats for Instinct
- **Not pro matches.** Pro players don't use this starter deck. Only 4 of about 900 RoyaleTube pro replays matched 6/8, and one of those was 608p.
- **Where they come from.** 3 videos are TV Royale replays. The other 23 are new-account walkthroughs and "playing from scratch" videos, which use this deck early on.
- **Uncut means uncut matches.** Every match is a full match at 1x. But walkthroughs hold several matches, with menu, chest and loading screens in between. Instinct should split at non-arena frames.
- **Mixed decks.** Some videos change one or two cards between matches. Mini P.E.K.K.A in place of Valkyrie is the most common.

## Rejected after checking
- v1MtekZ4I0w (2v2 mode)
- GBzj23Dvhxw (608p)
- vqCt2VNQ9GU, Vp1062UPptc, Tw35OXG8fGI (fewer than 6 locked cards seen)
- ZbFyme6cQtM, nAerccojFQ4 (other decks)
- umm76Z0tk7A (540p)
