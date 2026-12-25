"""Shared helpers for the dance pose pipeline (plan: dance-data/PLAN.md).

Run as a CLI: python -I scripts/dance/pose/common.py <check-raw|check-crops> ...
"""
import argparse
import json
import math
import os
import statistics
import sys

import numpy as np

JOINTS = [
    "head", "neck", "spineU", "spineL", "lShoulder", "rShoulder", "lElbow", "rElbow",
    "lWrist", "rWrist", "hipC", "lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle",
]
N_JOINTS = len(JOINTS)  # 17

# Spine chain neck -> spineU -> spineL -> hipC. COCO-17 and MediaPipe-33 have no torso points between
# the shoulders and the hips, so spineU/spineL are straight interpolation of neck -> hipC at these
# fractions. conf = min(neck conf, hipC conf). hipC is always the midpoint of lHip and rHip.
SPINE_T = {"spineU": 1.0 / 3.0, "spineL": 2.0 / 3.0}

# l/r always means the dancer's anatomical side (plan 0.3).
LR_PAIRS = [
    ("lShoulder", "rShoulder"), ("lElbow", "rElbow"), ("lWrist", "rWrist"),
    ("lHip", "rHip"), ("lKnee", "rKnee"), ("lAnkle", "rAnkle"),
]
_SWAP = {}
for _a, _b in LR_PAIRS:
    _SWAP[_a] = _b
    _SWAP[_b] = _a

CONF_MIN = 0.3

# target joint -> source indices (averaged when more than one). head is special.
COCO17 = {
    "neck": [5, 6], "lShoulder": [5], "rShoulder": [6],
    "lElbow": [7], "rElbow": [8], "lWrist": [9], "rWrist": [10],
    "hipC": [11, 12], "lHip": [11], "rHip": [12], "lKnee": [13], "rKnee": [14],
    "lAnkle": [15], "rAnkle": [16],
}
COCO17_HEAD_NOSE = 0
COCO17_HEAD_CENTROID = [1, 2, 3, 4]  # eyes and ears

MEDIAPIPE33 = {
    "neck": [11, 12], "lShoulder": [11], "rShoulder": [12],
    "lElbow": [13], "rElbow": [14], "lWrist": [15], "rWrist": [16],
    "hipC": [23, 24], "lHip": [23], "rHip": [24], "lKnee": [25], "rKnee": [26],
    "lAnkle": [27], "rAnkle": [28],
}
MEDIAPIPE33_HEAD_NOSE = 0
MEDIAPIPE33_HEAD_CENTROID = [2, 5, 7, 8]  # eyes and ears


def _avg(kpts, idxs):
    """Average points [x, y, conf]; conf = min. None when any is missing."""
    pts = []
    for i in idxs:
        k = kpts[i] if i < len(kpts) else None
        if k is None or k[2] is None or k[2] <= 0:
            return None
        pts.append(k)
    x = sum(p[0] for p in pts) / len(pts)
    y = sum(p[1] for p in pts) / len(pts)
    return [x, y], min(p[2] for p in pts)


def derive_spine(joints, conf=None):
    """Set spineU/spineL on the neck -> hipC line (in place). conf = min(neck, hipC) when conf is given."""
    a, b = joints.get("neck"), joints.get("hipC")
    for name, t in SPINE_T.items():
        if a is None or b is None:
            joints[name] = None
            if conf is not None:
                conf[name] = 0.0
            continue
        joints[name] = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
        if conf is not None:
            conf[name] = min(conf.get("neck", 0.0), conf.get("hipC", 0.0))


def recenter_hips(joints):
    """Translate lHip/rHip together so their midpoint equals hipC (in place); keeps the hip vector.
    Does nothing unless both hips and hipC exist (never invents a hip offset)."""
    l, r, c = joints.get("lHip"), joints.get("rHip"), joints.get("hipC")
    if l is None or r is None or c is None:
        return
    dx, dy = c[0] - (l[0] + r[0]) / 2, c[1] - (l[1] + r[1]) / 2
    joints["lHip"] = [l[0] + dx, l[1] + dy]
    joints["rHip"] = [r[0] + dx, r[1] + dy]


def finish_torso(joints, conf=None):
    """Make the torso joints consistent: hips centred on hipC, spine interpolated from neck -> hipC."""
    recenter_hips(joints)
    derive_spine(joints, conf)
    return joints


def map_keypoints(kpts, table, nose_idx, centroid_idx):
    """kpts: list of [x, y, conf]. Returns (joints, conf, headRule)."""
    joints = {name: None for name in JOINTS}
    conf = {name: 0.0 for name in JOINTS}
    for name, idxs in table.items():
        r = _avg(kpts, idxs)
        if r is not None:
            joints[name], conf[name] = r
    derive_spine(joints, conf)
    rule = "nose"
    head = _avg(kpts, centroid_idx)
    if head is not None and head[1] >= CONF_MIN:
        rule = "eyes_ears_centroid"
    else:
        head = _avg(kpts, [nose_idx])
    if head is not None:
        joints["head"], conf["head"] = head
    return joints, conf, rule


def map_coco17(kpts):
    return map_keypoints(kpts, COCO17, COCO17_HEAD_NOSE, COCO17_HEAD_CENTROID)


def map_mediapipe33(kpts):
    return map_keypoints(kpts, MEDIAPIPE33, MEDIAPIPE33_HEAD_NOSE, MEDIAPIPE33_HEAD_CENTROID)


def swap_lr(d):
    """Return a copy of a per-joint dict with l/r names exchanged."""
    return {_SWAP.get(k, k): v for k, v in d.items()}


# ---- crops -----------------------------------------------------------------

class Crop:
    """Crop canvas: det = (src - origin) * scale + pad, so src = origin + (det - pad) / scale.

    pad (padX, padY) is the offset of the scaled crop inside the square canvas.
    """

    def __init__(self, x0, y0, scale, padX=0, padY=0, **_extra):
        self.x0, self.y0, self.scale = x0, y0, scale
        self.padX, self.padY = padX, padY

    def to_dict(self):
        return {"x0": self.x0, "y0": self.y0, "scale": self.scale,
                "padX": self.padX, "padY": self.padY}

    @classmethod
    def from_dict(cls, d):
        return cls(d["x0"], d["y0"], d["scale"], d.get("padX", 0), d.get("padY", 0))

    def to_src(self, pt):
        if pt is None:
            return None
        return [self.x0 + (pt[0] - self.padX) / self.scale,
                self.y0 + (pt[1] - self.padY) / self.scale]

    def to_det(self, pt):
        if pt is None:
            return None
        return [(pt[0] - self.x0) * self.scale + self.padX,
                (pt[1] - self.y0) * self.scale + self.padY]


def unflip_point(pt, width):
    """Undo a horizontal flip of an image of the given width: x' = W - x."""
    if pt is None:
        return None
    return [width - pt[0], pt[1]]


def unflip_joints(joints, conf, width):
    """Map flipped-image detections back: mirror x and swap l/r names."""
    j = {k: unflip_point(v, width) for k, v in joints.items()}
    return swap_lr(j), swap_lr(conf)


# ---- ingest ----------------------------------------------------------------

def repo_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def default_ingest():
    return os.path.join(repo_root(), "dance-data", "ingest.json")


def kept_frames(ingest_path, gid):
    """Return [(n, delayMs, frame_path)] for the kept frames of one GIF.

    The "path" fields in ingest.json point elsewhere; map by n to
    <ingest dir>/frames/<id>/frame-%06d.png.
    """
    with open(ingest_path) as f:
        ing = json.load(f)
    base = os.path.join(os.path.dirname(os.path.abspath(ingest_path)), "frames", gid)
    return [(fr["n"], fr["delayMs"], os.path.join(base, "frame-%06d.png" % fr["n"]))
            for fr in ing[gid]["frames"]]


def torso_length(poses):
    """Median neck-to-hipC distance over frames. poses: list of joint dicts."""
    ds = []
    for j in poses:
        a, b = j.get("neck"), j.get("hipC")
        if a is not None and b is not None:
            ds.append(math.hypot(a[0] - b[0], a[1] - b[1]))
    return statistics.median(ds) if ds else None


# ---- raw output schema -----------------------------------------------------

def validate_raw(frames, expected_ns=None):
    """Return a list of error strings (empty when valid)."""
    errs = []
    if not isinstance(frames, list):
        return ["top level must be a list of per-frame records"]
    for i, fr in enumerate(frames):
        tag = "frame[%d]" % i
        if not isinstance(fr, dict):
            errs.append(tag + ": not an object")
            continue
        if not isinstance(fr.get("n"), int):
            errs.append(tag + ": n must be int")
        for key in ("joints", "conf"):
            d = fr.get(key)
            if not isinstance(d, dict):
                errs.append("%s: %s missing" % (tag, key))
            elif set(d) != set(JOINTS):
                errs.append("%s: %s keys differ from the %d joints" % (tag, key, N_JOINTS))
        j, c = fr.get("joints"), fr.get("conf")
        if isinstance(j, dict) and isinstance(c, dict) and set(j) == set(c) == set(JOINTS):
            for name in JOINTS:
                v, cf = j[name], c[name]
                if v is not None and not (isinstance(v, list) and len(v) == 2
                                          and all(isinstance(t, (int, float)) for t in v)):
                    errs.append("%s: joints.%s must be [x, y] or null" % (tag, name))
                if not isinstance(cf, (int, float)) or not 0 <= cf <= 1:
                    errs.append("%s: conf.%s must be 0..1" % (tag, name))
                elif v is None and cf != 0:
                    errs.append("%s: conf.%s must be 0 when joint is null" % (tag, name))
        bb = fr.get("bbox")
        if not (isinstance(bb, list) and len(bb) == 4):
            errs.append(tag + ": bbox must be [x,y,w,h]")
        if fr.get("variant") not in ("plain", "flip"):
            errs.append(tag + ": variant must be plain or flip")
        for key in ("detector", "headRule"):
            if not isinstance(fr.get(key), str):
                errs.append("%s: %s must be a string" % (tag, key))
    if expected_ns is not None:
        recs = [fr for fr in frames if isinstance(fr, dict)]
        seen = {}
        for fr in recs:
            key = (fr.get("n"), fr.get("variant"))
            seen[key] = seen.get(key, 0) + 1
        dups = [k for k, c in seen.items() if c > 1]
        if dups:
            errs.append("duplicate (n, variant) records: %s" % dups[:5])
        got = {k[0] for k in seen}
        if got != set(expected_ns):
            errs.append("frame ids %s do not match kept frames %s" % (sorted(got, key=str), list(expected_ns)))
        missing = [n for n in expected_ns if (n, "plain") not in seen]
        if missing:
            errs.append("kept frames without a plain record: %s" % missing[:10])
    return errs


def coverage(frames):
    """Share of frames with all 17 joints non-null and conf >= CONF_MIN."""
    if not frames:
        return 0.0
    ok = sum(1 for fr in frames
             if all(fr["joints"][k] is not None and fr["conf"][k] >= CONF_MIN for k in JOINTS))
    return ok / len(frames)


def plain_only(frames):
    return [fr for fr in frames if fr.get("variant") == "plain"]


# ---- CLI -------------------------------------------------------------------

def cmd_check_raw(args):
    try:
        with open(args.path) as f:
            frames = json.load(f)
    except (OSError, ValueError) as e:
        print("FAIL: cannot read %s: %s" % (args.path, e))
        return 1
    try:
        ns = [k[0] for k in kept_frames(args.ingest, args.id)]
    except (OSError, ValueError, KeyError) as e:
        print("FAIL: cannot read kept frames for %s: %r" % (args.id, e))
        return 1
    errs = validate_raw(frames, ns)
    if errs:
        print("FAIL %s: %d error(s)" % (args.path, len(errs)))
        for e in errs[:20]:
            print("  " + e)
        return 1
    pl = plain_only(frames)
    fl = [fr for fr in frames if fr.get("variant") == "flip"]
    print("OK %s id=%s frames=%d records=%d plain_coverage=%.3f flip_coverage=%.3f"
          % (args.path, args.id, len(pl), len(frames), coverage(pl), coverage(fl)))
    return 0


# ---- figure-box estimate (used by make_crops.py and check-crops) -----------
#
# Method per GIF (source pixels, clipped to the frame):
#   lawyer-morty : pixel segmentation. Difference from the per-pixel median of
#                  all kept frames, near-white (paper) pixels dropped, only
#                  pixels in a window around the eye-draft hipC/neck seed,
#                  1-99 percentile extent of the mask.
#   happy-dance  : pixel segmentation, non-white (min channel < 235) on the
#                  white background, small specks removed.
#   dancing, morty-dancing : coloured backgrounds, so segmentation is
#                  unreliable; eye-draft joint extent plus a margin (head
#                  0.6 torso above the head joint, other sides 0.15 torso).
FIG_MARGIN_HEAD = 0.6
FIG_MARGIN_SIDE = 0.15


def _eye_draft(gid):
    with open(os.path.join(repo_root(), "dance-data", "eye-draft", gid + ".json")) as f:
        return {int(k): v for k, v in json.load(f).items()}


def _joint_extent(joints, torso, w, h):
    pts = [p for p in joints.values() if p is not None]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    head = joints.get("head")
    top = min(ys)
    if head is not None:
        top = min(top, head[1] - FIG_MARGIN_HEAD * torso)
    m = FIG_MARGIN_SIDE * torso
    return [max(0, min(xs) - m), max(0, top), min(w, max(xs) + m), min(h, max(ys) + m)]


def _trim_box(mask, lo=1, hi=99):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(np.percentile(xs, lo)), float(np.percentile(ys, lo)),
            float(np.percentile(xs, hi)) + 1, float(np.percentile(ys, hi)) + 1]


def figure_boxes(gid, ingest):
    """{n: [x0, y0, x1, y1]} estimated figure box in source pixels per kept frame."""
    import cv2
    kept = kept_frames(ingest, gid)
    imgs = {n: cv2.imread(p) for n, _d, p in kept}
    out = {}
    if gid in ("dancing", "morty-dancing"):
        draft = _eye_draft(gid)
        torso = torso_length(list(draft.values()))
        for n, im in imgs.items():
            h, w = im.shape[:2]
            out[n] = _joint_extent(draft[n], torso, w, h)
    elif gid == "happy-dance":
        for n, im in imgs.items():
            m = (im.min(axis=2) < 235).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            out[n] = _trim_box(m, 0, 100)
    elif gid == "lawyer-morty":
        draft = _eye_draft(gid)
        stack = np.stack([imgs[n] for n in sorted(imgs)]).astype(np.float32)
        bg = np.median(stack, axis=0)
        for n, im in imgs.items():
            h, w = im.shape[:2]
            d = draft[n]
            sx = (d["hipC"][0] + d["neck"][0]) / 2
            diff = np.abs(im.astype(np.float32) - bg).max(axis=2)
            m = ((diff > 40) & (im.min(axis=2) <= 200)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            win = np.zeros_like(m)
            win[:, int(max(0, sx - 45)):int(min(w, sx + 45))] = 1  # seed window
            win[160:, :] = 0  # floor-edge specks
            out[n] = _trim_box(m * win)
    else:
        raise KeyError(gid)
    return out


COV_MIN, COV_MAX = 0.60, 0.85


def cmd_check_crops(args):
    root = os.path.join(repo_root(), "dance-data", "work", "crops")
    ids = [i for i in args.ids.split(",") if i]
    if not ids:
        print("FAIL: --ids is empty")
        return 1
    bad = 0
    sheets = []
    for gid in ids:
        try:
            kept = kept_frames(args.ingest, gid)
            with open(os.path.join(root, gid + ".json")) as f:
                recs = {r["n"]: r for r in json.load(f)}
            figs = figure_boxes(gid, args.ingest)
        except (OSError, ValueError, KeyError) as e:
            print("FAIL %s: %r" % (gid, e))
            bad += 1
            continue
        covs = []
        for n, _d, _p in kept:
            r = recs.get(n)
            if r is None:
                print("FAIL %s n=%d: no crop record" % (gid, n))
                bad += 1
                continue
            if not os.path.isfile(os.path.join(root, gid, "frame-%06d.png" % n)):
                print("FAIL %s n=%d: crop PNG missing" % (gid, n))
                bad += 1
                continue
            f = figs[n]
            c = Crop.from_dict(r)
            a, b = c.to_det([f[0], f[1]]), c.to_det([f[2], f[3]])
            cov = max(b[0] - a[0], b[1] - a[1]) / r["canvas"]
            covs.append(cov)
            if not COV_MIN <= cov <= COV_MAX:
                print("FAIL %s n=%d: coverage %.3f outside %.2f-%.2f" % (gid, n, cov, COV_MIN, COV_MAX))
                bad += 1
        if covs:
            print("%s: frames=%d coverage min=%.3f mean=%.3f max=%.3f"
                  % (gid, len(covs), min(covs), sum(covs) / len(covs), max(covs)))
        sp = os.path.join(root, "sheet-%s.png" % gid)
        if not os.path.isfile(sp):
            print("FAIL %s: sheet missing" % gid)
            bad += 1
        sheets.append(sp)
    if bad:
        print("FAIL: %d problem(s)" % bad)
        return 1
    print("OK crops")
    for sp in sheets:
        print("sheet: " + sp)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("check-raw", help="validate a raw detector output file")
    r.add_argument("path")
    r.add_argument("--id", required=True)
    r.add_argument("--ingest", default=default_ingest())
    r.set_defaults(fn=cmd_check_raw)
    c = sub.add_parser("check-crops", help="verify per-frame crops and figure coverage")
    c.add_argument("--ids", default="")
    c.add_argument("--ingest", default=default_ingest())
    c.set_defaults(fn=cmd_check_crops)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
