"""Find units on a 720x1600 RGB match frame by their level badge: side, HP and position. The unit TYPE is not read.

Enemy units carry a small red badge, with an HP bar to its right once damaged. Our units get a blue one only once
damaged, so OUR UNDAMAGED UNITS ARE NOT FOUND. Badges hidden behind others are missed too.
Not used by the state extractor yet: the archetype channels need the unit type, and a frame takes about 120 ms.
  python3 vision/units.py IMAGE OUT.png     draw what is found
"""
import json, sys
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).parent
ARENA = json.loads((HERE / "calibration.json").read_text())["arena"]
_z = np.load(HERE / "badges.npz")
BADGE = {s: (_z[s + "_rgb"], np.repeat(_z[s + "_mask"][..., None], 3, 2)) for s in ("ally", "enemy")}
H, W = _z["ally_mask"].shape
TOP, BOTTOM = 190, 1210      # rows searched: the arena, above the hand
MAX_ERR = {"enemy": 1500, "ally": 3900}  # mean squared colour error on the badge frame; _digits rejects the rest
FEET = 60                    # ponytail: badge-to-feet distance in px, one value for all; make it per type once types are read


def _digits(c, side):
    """Share of the badge centre with the digit colour: white on red, yellow on blue."""
    r, g, b = (c[4:-5, 4:-4, i].astype(int) for i in range(3))
    return ((r > 200) & (g > 180) & (b > 180)).mean() if side == "enemy" else ((r > 200) & (g > 170) & (b < 90)).mean()


def _bar(im, x, y, side):
    """(filled fraction, bar width px) of the HP bar right of the badge at x, y; (1.0, 0) if there is none (undamaged)."""
    r, g, b = im[y + 10:y + 14, x + W + 1:x + W + 90].astype(int).mean(0).T
    flash = (r > 200) & (b > 150) & (b > g - 15)  # the filled part blinks white or pink on a hit
    if side == "enemy":
        full, empty = (r > 170) & (g < 90) & (b < 140) | flash, (r < 170) & (g < 75) & (b < 110) & (r > g + 20)
    else:
        full, empty = (b > 190) & (g > 140) & (r < 190) | flash, (b > r + 15) & (b > g) & (b < 150) & (g < 115) & (r < 115)
    off = ~(full | empty)
    stop = np.flatnonzero(off[:-1] & off[1:])  # one odd pixel is the blended edge of the fill
    n = stop[0] if len(stop) else len(r)
    if n < 15:
        return 1.0, 0
    return float(np.clip(full[:n].sum() / (n - 3), .02, 1)), int(n)  # last 3 px: outline; a unit on screen is alive


def find_units(im):
    """-> list of dict(side, hp 0-1, x, y in tiles seen from our side (y 0 = enemy end), badge = [left, top] px, err)."""
    area, out = im[TOP:BOTTOM].astype(np.float32), []
    for side, (rgb, mask) in BADGE.items():
        d = cv2.matchTemplate(area, rgb, cv2.TM_SQDIFF, mask=mask) / mask.sum()
        while True:
            err, _, (x, y), _ = cv2.minMaxLoc(d)
            if err > MAX_ERR[side]:
                break
            d[max(0, y - 8):y + 9, max(0, x - 8):x + 9] = np.inf
            y += TOP
            if _digits(im[y:y + H, x:x + W], side) < .12:
                continue
            hp, w = _bar(im, x, y, side)
            cx, fy = x + (W + w) / 2, y + FEET
            tx = (cx / im.shape[1] - ARENA[0]) / (ARENA[2] - ARENA[0]) * 18
            ty = (fy / im.shape[0] - ARENA[1]) / (ARENA[3] - ARENA[1]) * 32
            out.append(dict(side=side, hp=round(hp, 3), x=float(np.clip(tx, 0, 17.99)), y=float(np.clip(ty, 0, 31.99)),
                            badge=[int(x), int(y)], err=round(float(err))))
    return out


def draw(im):
    o = im[..., ::-1].copy()
    for u in find_units(im):
        c = (255, 120, 0) if u["side"] == "ally" else (0, 0, 255)
        x, y = u["badge"]
        cv2.rectangle(o, (x - 2, y - 2), (x + W + 1, y + H + 1), c, 2)
        fx = int((ARENA[0] + u["x"] / 18 * (ARENA[2] - ARENA[0])) * im.shape[1])
        fy = int((ARENA[1] + u["y"] / 32 * (ARENA[3] - ARENA[1])) * im.shape[0])
        cv2.drawMarker(o, (fx, fy), c, cv2.MARKER_CROSS, 22, 3)
        cv2.putText(o, f"{u['hp']:.2f}", (x - 2, y - 7), 0, .7, (0, 0, 0), 4)
        cv2.putText(o, f"{u['hp']:.2f}", (x - 2, y - 7), 0, .7, (255, 255, 255), 2)
    return o


if __name__ == "__main__":
    cv2.imwrite(sys.argv[2], draw(cv2.imread(sys.argv[1])[..., ::-1].copy()))
