"""Action (action_card_slot 0 = wait, 1-4 = hand slot 0-3; zone [row 0-7, col 0-11]) -> screen taps. Dry-run only for now.
ASSUMPTION: the 8 tactical rows span the whole arena (2 spatial rows each); mapping not confirmed in the schema yet.
  python vision/adb_executor.py --dry-run SLOT ROW COL"""
import argparse, json, re, subprocess
from pathlib import Path

CAL = json.loads((Path(__file__).parent / "calibration.json").read_text())


def taps(slot, row, col, W, H):
    assert 0 <= slot <= 4 and 0 <= row < 8 and 0 <= col < 12, "action out of range"
    if slot == 0:
        return []
    a, b = CAL["hand_slots"][slot - 1], CAL["arena"]
    card = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    tile = (b[0] + (b[2] - b[0]) * (col + .5) / 12, b[1] + (b[3] - b[1]) * (row + .5) / 8)
    return [(round(x * W), round(y * H)) for x, y in (card, tile)]


def screen_size():
    out = subprocess.run(["adb", "shell", "wm", "size"], capture_output=True, text=True, check=True).stdout
    return map(int, re.findall(r"(\d+)x(\d+)", out)[-1])  # last line = override size if one is set


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", required=True, help="mandatory: live taps are not enabled yet")
    for n in ("slot", "row", "col"):
        p.add_argument(n, type=int)
    a = p.parse_args()
    for x, y in taps(a.slot, a.row, a.col, *screen_size()):
        print(f"DRY-RUN adb shell input tap {x} {y}")
    if a.slot == 0:
        print("DRY-RUN wait: no tap")
