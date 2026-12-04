"""Phone frame -> canonical state (contracts/state_schema.json): spatial [14,16,12], global [20].

  python vision/state_extractor.py live OUT_DIR [max_seconds]   record a running match at 2 Hz
  python vision/state_extractor.py overlay IMAGE OUT_PNG        draw calibration boxes
Unreadable values are listed in `uncertain`, never silently trusted.
"""
import base64, json, sys, time
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).parent
CAL = json.loads((HERE / "calibration.json").read_text())
SCHEMA = json.loads((HERE.parent / "contracts/state_schema.json").read_text())
LOCKED = {c["name"]: c["id"] for c in SCHEMA["deck_config"]["cards"]}
TOWERS = ["ally_left", "ally_right", "ally_king", "enemy_left", "enemy_right", "enemy_king"]  # global_vector 13..18
MATCH_S, PLAY_NORM_S = 180.0, 30.0  # ASSUMPTION: schema names the *_norm fields but not their denominators
TROOP_FIELDS = [f"spatial_{i}" for i in range(12)]


def crop(im, b):
    H, W = im.shape[:2]
    return im[int(b[1] * H):max(int(b[3] * H), int(b[1] * H) + 1), int(b[0] * W):int(b[2] * W)]


def card_key(art):
    """Centre of the card art, grey and contrast-normalised (cards grey out when unaffordable)."""
    h, w = art.shape[:2]
    g = cv2.cvtColor(art[int(.18 * h):int(.68 * h), int(.18 * w):int(.82 * w)], cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (g - g.mean()) / (g.std() + 1e-6)


def glyphs(im):
    """Timer glyph bitmaps, left to right (colon dropped by height)."""
    c = crop(im, CAL["timer_digits"])
    c = cv2.resize(c, (300, 124), interpolation=cv2.INTER_CUBIC)
    m = (c.min(2) > 170).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    bs = sorted((s for s in st[1:] if 50 < s[3] < 110 and s[2] > 12), key=lambda s: s[0])
    return [cv2.resize(m[y:y + h, x:x + w] * 255, (20, 28), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            for x, y, w, h, _ in bs]


def gold(im, box):
    c = crop(im, box).astype(int)
    return ((c[..., 0] > 205) & (c[..., 1] > 170) & (c[..., 2] < 100)).mean() > 0.25  # tower rubble is duller


def bar_fill(im, box, ally):
    """Filled fraction of an HP bar (white = hit flash)."""
    c = crop(im, box).astype(int).mean(0)
    r, g, b = c.T
    on = (b > r + 60) & (b > 170) if ally else (r > g + 90) & (r > 170)
    on |= c.min(1) > 215
    if on.any():
        return (np.flatnonzero(on).max() + 1) / len(on)
    empty = np.abs(c - (65, 80, 113)).max(1) < 30  # bare ally track; enemy/king tracks fall through to None
    return 0.01 if empty.mean() > 0.8 else None    # alive, but the sliver is under one pixel


class Extractor:
    def __init__(self):
        z = np.load(HERE / "templates.npz")
        self.digits, self.digit_labels = z["digits"], z["digit_labels"]
        self.cards, self.names, self.costs = z["cards"], [str(n) for n in z["card_names"]], z["card_costs"]
        self.hp = dict.fromkeys(TOWERS, 1.0)
        self.gone = dict.fromkeys(TOWERS, 0)
        self.hand, self.pending, self.last_play, self.start = None, None, MATCH_S, None

    def timer(self, im):
        gs = glyphs(im)
        if len(gs) != 3:
            return None
        out = []
        for g in gs:
            d = np.abs(self.digits - g).mean((1, 2))
            if d.min() > 0.2:
                return None
            out.append(int(self.digit_labels[d.argmin()]))
        return out[0] * 60 + out[1] * 10 + out[2] if out[1] < 6 and out[0] <= 3 else None

    def card(self, im, box):
        s = (self.cards * card_key(crop(im, box))).mean((1, 2))
        return int(s.argmax()) if s.max() > 0.6 else None

    def tower(self, im, t, unc, field):
        c = CAL["towers"][t]
        if "idle_crown" in c and gold(im, c["idle_crown"]):
            self.hp[t], self.gone[t] = 1.0, 0  # king HP bar is hidden until the king is activated
        elif c["bar"] and gold(im, c["crown"]):
            fill, self.gone[t] = bar_fill(im, c["bar"], t.startswith("ally")), 0
            if fill is None:  # label visible but bar unreadable (effect over it) -> keep last value
                unc.append(field)
            else:
                self.hp[t] = fill
        else:  # label missing: destroyed, or briefly covered by an effect
            self.gone[t] += 1
            if c["bar"] and self.gone[t] >= 3:
                self.hp[t] = 0.0
            else:
                unc.append(field)
        return self.hp[t]

    def __call__(self, im):
        """-> dict(spatial, glob, card_mask, tile_mask, uncertain, time_left, cards) or None if not in a match."""
        left = self.timer(im)
        if left is None:
            return None
        unc = list(TROOP_FIELDS)  # ponytail: no archetype classifier yet -> channels stay 0 and are always flagged
        g = np.zeros(20, np.float32)
        bar = crop(im, CAL["elixir_bar"]).astype(int).mean(0)
        on = np.flatnonzero((bar[:, 0] > bar[:, 1] + 50) & (bar[:, 2] > bar[:, 1] + 50))
        elixir = round((on.max() + 1) / len(bar) * 10) if len(on) else 0
        g[0] = elixir / 10
        g[1] = np.clip((MATCH_S - left) / MATCH_S, 0, 1)
        if left <= 60:  # rule-derived, on-screen indicator never calibrated
            g[2] = 1
            unc.append("global_2")
        unc.append("global_3")  # overtime screen never seen: 0 is a default, not a reading

        hand = [self.card(im, b) for b in CAL["hand_slots"]]
        nxt = self.card(im, CAL["next_card"])
        mask = np.array([1, 0, 0, 0, 0], np.uint8)
        for i, k in enumerate(hand):
            if k is None:
                g[4 + i] = -1
                unc += [f"global_{4 + i}", f"global_{8 + i}"]
            else:
                g[4 + i], g[8 + i] = LOCKED.get(self.names[k], -1), self.costs[k] / 10
                mask[1 + i] = self.costs[k] <= elixir
        g[12] = LOCKED.get(self.names[nxt], -1) if nxt is not None else -1
        if nxt is None:
            unc.append("global_12")
        if None not in hand and hand != self.hand:  # hand changed on two consecutive reads -> a card was played
            if self.hand is None or hand == self.pending:
                if self.hand is not None:
                    self.last_play = left
                self.hand = hand
            self.pending = hand
        if self.start is None:
            self.start = left
        if self.last_play == MATCH_S and self.start < 170:  # joined mid-match: earlier plays were not seen
            unc.append("global_19")
        g[19] = np.clip((self.last_play - left) / PLAY_NORM_S, 0, 1)

        for i, t in enumerate(TOWERS):
            g[13 + i] = self.tower(im, t, unc, f"global_{13 + i}")

        sp = np.zeros((14, 16, 12), np.float32)
        ty, tx = np.arange(16) * 2 + 1.0, np.arange(12) * 1.5 + 0.75  # cell centres in tiles
        sp[13] = (ty >= 17)[:, None]  # own side; river is tiles 15-17
        for i, t in enumerate(TOWERS):
            x0, y0, x1, y1 = CAL["towers"][t]["tiles"]
            cells = np.ix_((ty >= y0) & (ty <= y1), (tx >= x0) & (tx <= x1))
            sp[12][cells] = g[13 + i]
            if g[13 + i] > 0:
                sp[13][cells] = 0
        if min(g[16], g[17]) == 0:  # ponytail: enemy-side pocket after a tower falls is not modelled
            unc.append("spatial_13")
        if any(f"global_{i}" in unc for i in range(13, 19)):
            unc.append("spatial_12")
        # ASSUMPTION: the 8x12 tactical grid spans the whole arena (spells target the enemy side); legal = both rows legal
        tile = sp[13].reshape(8, 2, 12).min(1).astype(np.uint8)
        return dict(spatial=sp, glob=g, card_mask=mask, tile_mask=tile, uncertain=sorted(set(unc)), time_left=left,
                    cards=[self.names[k] if k is not None else None for k in hand + [nxt]])


def message(s, ts):
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()
    return {"schema_version": "1.0.0", "timestamp_ms": int(ts), "source": "usb_phone",
            "spatial_grid_b64": b64(s["spatial"]), "global_vector": [float(v) for v in s["glob"]],
            "legal_card_mask": s["card_mask"].tolist(), "legal_tile_mask_b64": b64(s["tile_mask"])}


def validate(sp, g, cm, tm):
    assert sp.shape[1:] == (14, 16, 12) and g.shape[1:] == (20,) and cm.shape[1:] == (5,) and tm.shape[1:] == (8, 12)
    assert sp.dtype == g.dtype == np.float32 and tm.dtype == np.uint8
    assert np.isfinite(sp).all() and np.isfinite(g).all()
    assert (sp >= 0).all() and (sp <= 1).all()
    unit = g[:, [0, 1, 2, 3, 8, 9, 10, 11, *range(13, 20)]]
    assert (unit >= 0).all() and (unit <= 1).all()
    ids = g[:, [4, 5, 6, 7, 12]]
    assert np.isin(ids, np.arange(-1, 8)).all()
    assert not (cm[:, 1:].astype(bool) & (g[:, 8:12] > g[:, :1] + 1e-6)).any(), "unaffordable card marked legal"


def overlay(im):
    o = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    H, W = o.shape[:2]
    P = lambda x, y: (int(x * W), int(y * H))
    def box(b, col, name):
        cv2.rectangle(o, P(*b[:2]), P(*b[2:]), col, 2)
        cv2.putText(o, name, (P(*b[:2])[0], P(*b[:2])[1] - 4), 0, W / 2200, col, 1, cv2.LINE_AA)
    x0, y0, x1, y1 = CAL["arena"]
    for r in range(17):
        tac = r % 2 == 0  # thick yellow = tactical 8x12, thin white = 16x12
        cv2.line(o, P(x0, y0 + (y1 - y0) * r / 16), P(x1, y0 + (y1 - y0) * r / 16), (0, 255, 255) if tac else (255, 255, 255), 2 if tac else 1)
    for c in range(13):
        cv2.line(o, P(x0 + (x1 - x0) * c / 12, y0), P(x0 + (x1 - x0) * c / 12, y1), (255, 255, 255), 1)
    box(CAL["timer_digits"], (0, 0, 255), "timer")
    box(CAL["elixir_bar"], (0, 255, 0), "elixir")
    box(CAL["next_card"], (0, 165, 255), "next")
    for i, b in enumerate(CAL["hand_slots"]):
        box(b, (0, 165, 255), f"slot{i}")
    for t, c in CAL["towers"].items():
        for k in ("bar", "idle_crown"):
            if c.get(k):
                box(c[k], (0, 0, 255), t)
    return o


def live(out, max_s=170.0):
    from phone_capture import PhoneCapture
    out = Path(out)
    (out / "frames").mkdir(parents=True, exist_ok=False)
    cap, ex, rows, ms = PhoneCapture(), Extractor(), [], []
    t0, tick, miss = time.time(), 0, 0
    try:
        with open(out / "states.jsonl", "w") as fj, open(out / "extraction_report.jsonl", "w") as fr:
            while time.time() - t0 < max_s and not (rows and miss >= 10):  # 5 s without a timer = match over
                time.sleep(max(0, t0 + tick * 0.5 - time.time()))
                tick += 1
                im, ts, stale = cap.get()
                a = time.time()
                s = ex(im) if im is not None else None
                if s is None:
                    miss += 1
                    continue
                miss = 0
                ms.append((time.time() - a) * 1000)
                now = int(time.time() * 1000)
                cv2.imwrite(str(out / f"frames/{len(rows):04d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
                fj.write(json.dumps(message(s, ts)) + "\n")
                fr.write(json.dumps({"i": len(rows), "decision_ms": now, "frame_ms": ts, "stale": bool(stale), "time_left_s": s["time_left"],
                                     "cards": s["cards"], "uncertain_fields": s["uncertain"]}) + "\n")
                rows.append((s["spatial"], s["glob"], s["card_mask"], s["tile_mask"], ts, stale))
    finally:
        cap.close()
    if not rows:
        sys.exit("no match frames seen")
    sp, g, cm, tm, ts, stale = map(np.stack, zip(*rows))
    np.savez_compressed(out / "states.npz", spatial_grid=sp, global_vector=g, legal_card_mask=cm, legal_tile_mask=tm, timestamps=ts)
    validate(sp, g, cm, tm)
    print(f"VALID rows={len(rows)} span={(ts[-1] - ts[0]) / 1000:.1f}s unique_frames={len(set(ts))} stale={stale.sum()} extract_p95={np.percentile(ms, 95):.1f}ms")


if __name__ == "__main__":
    if sys.argv[1] == "live":
        live(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 170.0)
    else:
        cv2.imwrite(sys.argv[3], overlay(cv2.cvtColor(cv2.imread(sys.argv[2]), cv2.COLOR_BGR2RGB)))
