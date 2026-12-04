"""Ground truth read by eye from the first Training Camp recording. Run: python vision/test_state_extractor.py"""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from state_extractor import Extractor, validate
from adb_executor import taps

D = Path(__file__).parent.parent / "data/dataset_store/phone_live_sample_000_slow/frames"
TIMES = {2: "2:27", 6: "2:25", 10: "2:23", 14: "2:21", 19: "2:19", 23: "2:17", 27: "2:15", 31: "2:13", 35: "2:10", 39: "2:09",
         43: "2:07", 47: "2:05", 51: "2:03", 55: "2:01", 59: "1:59", 63: "1:56", 68: "1:54", 72: "1:52", 76: "1:50", 80: "1:48",
         84: "1:46", 89: "1:44", 93: "1:42", 97: "1:39", 102: "1:37", 106: "1:35", 110: "1:33", 114: None, 119: None}

def cards_match():
    """Second recording: cards played by hand, towers under fire, camera shake. Labels read by eye."""
    g, d, m, t, k, l, v, T, e = "goblin_barrel", "baby_dragon", "mini_pekka", "dart_goblin", "knight", "the_log", "valkyrie", "tesla", "empty"
    hands = {0: [g, d, m, t, k], 31: [g, d, m, t, k], 37: [k, d, m, t, T], 40: [k, e, m, t, T], 42: [k, e, m, e, T], 51: [k, T, m, v, l],
             54: [e, T, m, v, l], 57: [l, T, m, v, g], 65: [e, T, m, v, g], 76: [g, T, m, v, d], 83: [e, T, m, v, d], 95: [d, T, m, v, t], 108: [d, T, t, v, k]}
    elixir = {0: 8, 31: 10, 35: 7, 37: 7, 40: 3, 42: 1, 45: 1, 51: 2, 54: 0, 57: 1, 65: 0, 76: 2, 79: 2, 83: 0, 92: 2, 108: 1}
    left = {73: 2021, 75: 1870, 76: 1457, 77: 1306, 78: 1155, 79: 591, 81: 289}
    right = {75: 2172, 76: 1648, 78: 1454, 79: 1319, 80: 1125, 81: 990, 82: 796, 83: 661, 84: 467, 85: 332, 86: 138, 87: 3}
    king = {85: 5304, 96: 4725, 99: 4121, 103: 2930, 106: 1884}
    ex, plays = Extractor(), []
    for i in range(109):
        before = ex.last_play
        s = ex(cv2.cvtColor(cv2.imread(str(D.parents[1] / f"phone_live_sample_000_cards/frames/{i:04d}.png")), cv2.COLOR_BGR2RGB))
        if ex.last_play != before: plays.append(i)
        if i in hands: assert s["cards"] == hands[i], (i, s["cards"])
        if i in elixir: assert round(s["glob"][0] * 10) == elixir[i], (i, s["glob"][0])
        for j, truth, top in ((13, left, 2172), (14, right, 2172), (15, king, 5304)):
            if i in truth: assert abs(s["glob"][j] - truth[i] / top) < .035, (i, j, s["glob"][j], truth[i] / top)
    assert plays == [32, 38, 41, 53, 65, 81, 103], plays


if __name__ == "__main__":
    assert taps(0, 0, 0, 1080, 2408) == [] and taps(1, 0, 0, 1080, 2408)[0] != taps(4, 0, 0, 1080, 2408)[0]
    assert taps(1, 0, 0, 1080, 2408)[1][1] < taps(1, 7, 0, 1080, 2408)[1][1]
    if not (D / "0002.png").exists():
        print(f"SKIP live recording checks: sample frames not found at {D}")
        print("ok (hardware-free taps check passed)")
        sys.exit(0)
    ex, S = Extractor(), {}
    for i, t in TIMES.items():
        im = cv2.cvtColor(cv2.resize(cv2.imread(str(D / f"{i:04d}.png")), (720, 1600), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        S[i] = s = ex(im)
        want = t and int(t[0]) * 60 + int(t[2:])
        assert (s and s["time_left"]) == want, (i, t, s and s["time_left"])
    g = lambda i, k: S[i]["glob"][k]
    assert all(s["cards"] == ["knight", "the_log", "dart_goblin", "valkyrie", "baby_dragon"] for s in S.values() if s)
    assert abs(g(2, 13) - 185 / 2172) < .04 and abs(g(19, 13) - 50 / 2172) < .04 and g(51, 13) == 0   # ally left falls
    assert g(84, 14) > .97 and g(2, 15) == 1 and abs(g(102, 15) / g(51, 15) - 4165 / 4899) < .03       # right, king
    assert all(g(i, k) > .97 for i in (2, 51, 97) for k in (16, 17, 18)) and g(2, 0) == 1
    r = [s for s in S.values() if s]
    validate(*(np.stack([s[k] for s in r]) for k in ("spatial", "glob", "card_mask", "tile_mask")))
    out = S[2]  # knight, the_log, dart_goblin, valkyrie: only knight (0) and valkyrie (4) are in the locked deck
    assert out["glob"][4:8].tolist() == [0, -1, -1, 4] and np.allclose(out["glob"][8:12], [.3, 0, 0, .4]) and out["card_mask"].tolist() == [1, 1, 0, 0, 1]
    s = Extractor()(cv2.cvtColor(cv2.imread(str(D.parents[3] / "vision/debug/step_10_match.png")), cv2.COLOR_BGR2RGB))
    assert s["time_left"] == 171 and abs(s["glob"][0] - .9) < 1e-6   # second known elixir value
    cards_match()
    print("ok")
