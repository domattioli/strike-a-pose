"""Draw 17-joint skeletons on the source frames (plan 7.3).

python -I scripts/dance/pose/overlay.py --id <id> [--poses dance-data/poses/<id>.json]
    [--out-dir dance-data/overlays/<id>]

Writes frame-NNNNNN.png per frame and sheet.png (10 columns). Left limbs are
orange, right limbs are cyan, centre line is green. Small frames are upscaled.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

LEFT = (0, 140, 255)    # BGR orange
RIGHT = (255, 200, 0)   # BGR cyan-ish
CENTER = (0, 200, 0)
BONES = [
    ("head", "neck", CENTER), ("neck", "spineU", CENTER), ("spineU", "spineL", CENTER),
    ("spineL", "hipC", CENTER),
    ("neck", "lShoulder", LEFT), ("lShoulder", "lElbow", LEFT), ("lElbow", "lWrist", LEFT),
    ("neck", "rShoulder", RIGHT), ("rShoulder", "rElbow", RIGHT), ("rElbow", "rWrist", RIGHT),
    ("hipC", "lHip", LEFT), ("lHip", "lKnee", LEFT), ("lKnee", "lAnkle", LEFT),
    ("hipC", "rHip", RIGHT), ("rHip", "rKnee", RIGHT), ("rKnee", "rAnkle", RIGHT),
]
SHORT = {"head": "H", "neck": "N", "hipC": "C", "spineU": "sU", "spineL": "sL", "lHip": "lH", "rHip": "rH", "lShoulder": "lS", "rShoulder": "rS",
         "lElbow": "lE", "rElbow": "rE", "lWrist": "lW", "rWrist": "rW",
         "lKnee": "lK", "rKnee": "rK", "lAnkle": "lA", "rAnkle": "rA"}
COLS = 10


def joint_color(name):
    return LEFT if name.startswith("l") else RIGHT if name.startswith("r") else CENTER


def draw(img, joints, n, scale):
    out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def pt(name):
        p = joints.get(name)
        if p is None:
            return None
        return (int(round(p[0] * scale)), int(round(p[1] * scale)))

    for a, b, col in BONES:
        pa, pb = pt(a), pt(b)
        if pa and pb:
            cv2.line(out, pa, pb, col, 2, cv2.LINE_AA)
    for name in common.JOINTS:
        p = pt(name)
        if p:
            cv2.circle(out, p, 4, joint_color(name), -1, cv2.LINE_AA)
            cv2.circle(out, p, 4, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(out, SHORT[name], (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(out, SHORT[name], (p[0] + 5, p[1] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, joint_color(name), 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (70, 22), (255, 255, 255), -1)
    cv2.putText(out, "n=%d" % n, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def main(argv=None):
    root = common.repo_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--id", required=True)
    ap.add_argument("--poses")
    ap.add_argument("--out-dir")
    ap.add_argument("--ingest", default=common.default_ingest())
    args = ap.parse_args(argv)
    poses_path = args.poses or os.path.join(root, "dance-data", "poses", args.id + ".json")
    out_dir = args.out_dir or os.path.join(root, "dance-data", "overlays", args.id)
    with open(poses_path) as f:
        poses = {int(k): v for k, v in json.load(f).items()}
    os.makedirs(out_dir, exist_ok=True)
    tiles = []
    for n, _d, path in common.kept_frames(args.ingest, args.id):
        img = cv2.imread(path)
        if img is None:
            print("skip n=%d: cannot read %s" % (n, path))
            continue
        fr = poses.get(n)
        scale = 3 if max(img.shape[:2]) < 400 else 1
        if fr is None:
            tile = cv2.resize(img, None, fx=scale, fy=scale)
            cv2.putText(tile, "n=%d NO POSE" % n, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        else:
            joints = {k: (v if isinstance(v, list) and len(v) == 2 else None)
                      for k, v in fr.items() if not k.startswith("_")}
            tile = draw(img, joints, n, scale)
        cv2.imwrite(os.path.join(out_dir, "frame-%06d.png" % n), tile)
        tiles.append(tile)
    if not tiles:
        print("FAIL: no frames drawn")
        return 1
    th = max(t.shape[0] for t in tiles)
    tw = max(t.shape[1] for t in tiles)
    rows = (len(tiles) + COLS - 1) // COLS
    sheet = np.full((rows * th, COLS * tw, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, COLS)
        sheet[r * th:r * th + t.shape[0], c * tw:c * tw + t.shape[1]] = t
    sp = os.path.join(out_dir, "sheet.png")
    cv2.imwrite(sp, sheet)
    small = sheet
    if sheet.shape[1] > 3000:
        f = 3000.0 / sheet.shape[1]
        small = cv2.resize(sheet, (3000, int(round(sheet.shape[0] * f))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(out_dir, "sheet.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 82])
    print("OK %d frames, sheet: %s" % (len(tiles), sp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
