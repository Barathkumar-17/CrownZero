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

if __name__ == "__main__":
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
    assert taps(0, 0, 0, 1080, 2408)[1][1] < taps(0, 7, 0, 1080, 2408)[1][1]
    s = Extractor()(cv2.cvtColor(cv2.imread(str(D.parents[3] / "vision/debug/step_10_match.png")), cv2.COLOR_BGR2RGB))
    assert s["time_left"] == 171 and abs(s["glob"][0] - .9) < 1e-6   # second known elixir value
    print("ok")
