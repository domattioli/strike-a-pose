"""Render one MP4 with a row per GIF: overlay on source (left), stick figure (right).

python -I scripts/dance/pose/render_video.py [--ids a,b,c,d] [--out dance-data/overlays/dance-all.mp4]
    [--row-height 240]

Each GIF plays at its own frame delays and loops independently on a common
timeline. Tick = gcd of all delays. Length = LCM of the loop durations when
<= 30 s, else 3 loops of the longest GIF.
"""
import argparse
import json
import math
import os
import subprocess
import sys
from functools import reduce

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import overlay  # noqa: E402

FFMPEG = "/opt/homebrew/bin/ffmpeg"
IDS = "lawyer-morty,dancing,morty-dancing,happy-dance"


def load_joints(root, gid):
    with open(os.path.join(root, "dance-data", "poses", gid + ".json")) as f:
        poses = json.load(f)
    out = {}
    for k, fr in poses.items():
        out[int(k)] = {name: (v if isinstance(v, list) and len(v) == 2 else None)
                       for name, v in fr.items() if not name.startswith("_")}
    return out


NODE = "node"
GAINS_MJS = os.path.join("scripts", "dance", "lib", "gains.mjs")


def apply_gains(root, gid, joints):
    """Stick-figure preview only: run the shared export gains (scripts/dance/lib/gains.mjs).

    Config is dance-data/rig/gains.json. Raw pose files are not modified.
    """
    payload = {str(k): v for k, v in joints.items()}
    res = subprocess.run([NODE, os.path.join(root, GAINS_MJS), gid, os.path.join(root, "dance-data", "rig", "gains.json")],
                         input=json.dumps(payload), capture_output=True, text=True, check=True, cwd=root)
    return {int(k): {n: (v if isinstance(v, list) and len(v) == 2 else None) for n, v in fr.items()}
            for k, fr in json.loads(res.stdout).items()}


def stick(joints, size, scale, torso):
    h, w = size
    img = np.full((int(round(h * scale)), int(round(w * scale)), 3), 255, np.uint8)

    def pt(name):
        p = joints.get(name)
        return None if p is None else (int(round(p[0] * scale)), int(round(p[1] * scale)))

    for a, b, col in overlay.BONES:
        pa, pb = pt(a), pt(b)
        if pa and pb:
            cv2.line(img, pa, pb, col, 4, cv2.LINE_AA)
    for name in common.JOINTS:
        p = pt(name)
        if p and name != "head":
            cv2.circle(img, p, 5, overlay.joint_color(name), -1, cv2.LINE_AA)
    hd = pt("head")
    if hd:
        r = max(8, int(round(0.38 * torso * scale))) if torso else 14
        cv2.circle(img, hd, r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, hd, r, overlay.CENTER, 4, cv2.LINE_AA)
    return img


def build_row_frames(root, gid, ingest, row_h, gains=True):
    kept = common.kept_frames(ingest, gid)
    joints = load_joints(root, gid)
    shown = apply_gains(root, gid, joints) if gains else joints
    torso = common.torso_length(list(joints.values()))
    tiles, delays = [], []
    for n, d, path in kept:
        img = cv2.imread(path)
        s = row_h / img.shape[0]
        j = joints.get(n, {})
        left = overlay.draw(img, j, n, s)
        right = stick(shown.get(n, {}), img.shape[:2], s, torso)  # gains on the stick figure only
        tiles.append((left, right, "%s  n=%d" % (gid, n)))
        delays.append(d)
    return tiles, delays


def pad_to(img, w):
    out = np.full((img.shape[0], w, 3), 255, np.uint8)
    out[:, :img.shape[1]] = img
    return out


def main(argv=None):
    root = common.repo_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ids", default=IDS)
    ap.add_argument("--out", default=os.path.join(root, "dance-data", "overlays", "dance-all.mp4"))
    ap.add_argument("--row-height", type=int, default=240)
    ap.add_argument("--ingest", default=common.default_ingest())
    ap.add_argument("--no-gains", action="store_true", help="draw raw poses on the stick figure")
    args = ap.parse_args(argv)
    ids = [i for i in args.ids.split(",") if i]
    rows = [build_row_frames(root, g, args.ingest, args.row_height, not args.no_gains) for g in ids]
    wl = max(t[0].shape[1] for tl, _ in rows for t in tl)
    wr = max(t[1].shape[1] for tl, _ in rows for t in tl)
    wl += wl % 2
    wr += wr % 2
    row_h = args.row_height + args.row_height % 2

    all_delays = [d for _t, ds in rows for d in ds]
    tick = reduce(math.gcd, all_delays)
    loops = [sum(ds) for _t, ds in rows]
    lcm = reduce(lambda a, b: a * b // math.gcd(a, b), loops)
    total = lcm if lcm <= 30000 else 3 * max(loops)
    total -= total % tick
    nticks = total // tick
    fps = 1000.0 / tick
    print("tick=%dms fps=%g loops=%s lcm=%dms total=%dms ticks=%d" % (tick, fps, loops, lcm, total, nticks))

    sched = []
    for _t, ds in rows:
        ends = np.cumsum(ds)
        loop = ends[-1]
        sched.append([int(np.searchsorted(ends, (k * tick) % loop, side="right")) for k in range(nticks)])

    W, H = wl + wr, row_h * len(ids)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cmd = [FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % (W, H),
           "-r", repr(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", args.out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(nticks):
        parts = []
        for (tiles, _ds), s in zip(rows, sched):
            l, r, label = tiles[s[k]]
            r = pad_to(r, wr)
            cv2.putText(r, label, (6, r.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 0), 1, cv2.LINE_AA)
            row = np.concatenate([pad_to(l, wl), r], axis=1)
            if row.shape[0] < row_h:
                row = np.vstack([row, np.full((row_h - row.shape[0], W, 3), 255, np.uint8)])
            parts.append(row)
        proc.stdin.write(np.ascontiguousarray(np.vstack(parts)).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    print("ffmpeg rc=%d out=%s size=%dx%d" % (rc, args.out, W, H))
    return rc


if __name__ == "__main__":
    sys.exit(main())
