"""Pick the best candidate per GIF, run the fallback ladder, write the deliverable (plan 4.2, 8, 8.3).

python -I scripts/dance/pose/fallback.py --id <id> [--no-redetect]

Writes dance-data/poses/<id>.json ({"<n>": {joint: [px, py], "_source": str, "_inferred": [..]}}) and the
sidecar dance-data/work/select/<id>.json (candidate table, winner, swapLog, rungs, hand-review list).

Candidates: every single detector and the ensemble, each with the savgol and One-Euro smoothers, built by
fuse.py. Ranking (plan 4.2): rubricScore, coverage, agreement (low), jitter (low).

Ladder, per failing frame, stopping at the first rung that lowers that frame's failure count:
1 ensemble swap, 2 tighter re-detect (6x, yolo/vitpose/rtmpose on that frame), 3 PCHIP from neighbours,
4 eye-draft similarity snap (conf 0.5, source eye), 5 hold the previous frame (at most 2 in a row).
Rungs 4 and 5 only run for frames with a jump or a missing joint, because an eye-draft or held frame can
satisfy a pose predicate for the wrong reason. Frames that stay failing go to the hand-review list.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import common  # noqa: E402
import fuse  # noqa: E402
import score  # noqa: E402

JOINTS = common.JOINTS
DETECTORS = ["yolo", "vitpose", "rtmpose", "mediapipe"]
ROOT = common.repo_root()
MAX_HOLD_RUN = 2


# ---- scoring helpers ---------------------------------------------------------

def to_internal(poses):
    """{n: {joint: [x,y]|None, '_inferred': []}} -> (poses, inferred) as score.load_poses returns."""
    p = {int(n): {j: fr.get(j) for j in JOINTS} for n, fr in poses.items()}
    inf = {int(n): set(fr.get("_inferred", []) or []) for n, fr in poses.items()}
    return p, inf


def auto_pairs(gid, poses, ingest):
    fdir = os.path.join(os.path.dirname(os.path.abspath(ingest)), "frames", gid)
    p, _ = to_internal(poses)
    if os.path.isdir(fdir) and all(score._ok(p[n].get("hipC")) for n in p):
        return score.source_jump_pairs(sorted(p), fdir, p)
    return set()


def evaluate(gid, poses, rubric, ns, ingest, auto=None):
    p, inf = to_internal(poses)
    if auto is None:
        auto = auto_pairs(gid, poses, ingest)
    return score.score_poses(gid, p, inf, rubric, ns, auto)


def frame_failures(gid, poses, rubric, torso, exempt_pairs_, n, ns):
    """Failure reasons for frame n: failing per-frame predicates, jumps into or out of n, missing joints."""
    p, inf = to_internal(poses)
    reasons = []
    fr = p[n]
    for j in JOINTS:
        if j not in inf[n] and not score._ok(fr.get(j)):
            reasons.append("missing " + j)
    for pred in rubric.get("predicates", []):
        if pred["check"] not in score.PER_FRAME:
            continue
        rng = pred.get("range")
        if rng and not rng[0] <= n <= rng[1]:
            continue
        if score._frame_ok(pred["check"], pred.get("params", {}), fr, torso) is not True:
            reasons.append("pred: " + pred["name"])
    i = ns.index(n)
    adj = []
    if i > 0:
        adj.append((ns[i - 1], n))
    if i + 1 < len(ns):
        adj.append((n, ns[i + 1]))
    for a, b in adj:
        if (a, b) in exempt_pairs_:
            continue
        pa, pb = p[a], p[b]
        if not (score._ok(pa.get("hipC")) and score._ok(pb.get("hipC"))):
            continue
        for j in JOINTS:
            if j == "hipC" or not (score._ok(pa.get(j)) and score._ok(pb.get(j))):
                continue
            ra = (pa[j][0] - pa["hipC"][0], pa[j][1] - pa["hipC"][1])
            rb = (pb[j][0] - pb["hipC"][0], pb[j][1] - pb["hipC"][1])
            if score.dist(ra, rb) / torso > score.JUMP_LIMIT:
                reasons.append("jump %s %d->%d" % (j, a, b))
    return reasons


# ---- candidates --------------------------------------------------------------

def build_candidates(gid, ingest, cand_dir):
    cands = []
    for mode in ["ensemble"] + ["single:" + d for d in DETECTORS]:
        for sm in ("savgol", "oneeuro"):
            name = "%s/%s" % (mode.replace("single:", ""), sm)
            out = os.path.join(cand_dir, name.replace("/", "-") + ".json")
            pout = os.path.join(cand_dir, name.replace("/", "-") + ".poses.json")
            fuse.main(["--id", gid, "--detectors", ",".join(DETECTORS), "--mode", mode, "--smoother", sm,
                       "--out", out, "--poses-out", pout, "--ingest", ingest])
            with open(out) as f:
                obj = json.load(f)
            cands.append({"name": name, "mode": mode, "smoother": sm, "poses": obj["poses"],
                          "swapLog": obj["swapLog"], "fuse": obj["metrics"]["_final"],
                          "perDetector": {d: obj["metrics"][d] for d in DETECTORS}})
    return cands


def rank_key(c):
    r = c["rep"]
    f = c["fuse"]
    return (-r["score"], r["jump_count"], -f["coverage"], f.get("agreement") if f.get("agreement") is not None else 9,
            f["jitter"] if f["jitter"] is not None else 9)


# ---- rungs -------------------------------------------------------------------

def copy_poses(poses):
    return {n: {k: (list(v) if isinstance(v, list) and len(v) == 2 and not isinstance(v[0], str) else
                    (list(v) if isinstance(v, list) else v)) for k, v in fr.items()} for n, fr in poses.items()}


def skeleton_box(fr, margin, w, h):
    pts = [fr[j] for j in JOINTS if score._ok(fr.get(j))]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    return [max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)]


class Redetector:
    """Lazy yolo/vitpose/rtmpose on a tight 6x crop of one frame."""

    def __init__(self):
        self.dets = None

    def load(self):
        import run_detector as rd
        self.rd = rd
        self.dets = []
        for cls in (rd.YoloDetector, rd.VitPoseDetector, rd.RtmPoseDetector):
            try:
                self.dets.append(cls())
            except Exception as e:  # keep going with the rest
                print("redetect: cannot load %s: %s" % (cls.__name__, e))

    def run(self, img, box):
        """Return a fuse frame (source px) from the median of the detectors on the crop, or None."""
        import cv2
        if self.dets is None:
            self.load()
        h, w = img.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        x1, y1 = max(x1, x0 + 8), max(y1, y0 + 8)
        side = max(x1 - x0, y1 - y0)
        scale = min(6.0, 960.0 / side)
        S = int(math.ceil(side * scale))
        crop = img[y0:min(h, y1), x0:min(w, x1)]
        big = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
        padY, padX = (S - big.shape[0]) // 2, (S - big.shape[1]) // 2
        canvas = cv2.copyMakeBorder(big, padY, S - big.shape[0] - padY, padX, S - big.shape[1] - padX,
                                    cv2.BORDER_REPLICATE)
        crp = common.Crop(x0, y0, scale, padX, padY)
        frames = []
        for d in self.dets:
            try:
                joints, conf, _rule, _b = d.detect(canvas, None)
            except Exception as e:
                print("redetect %s failed: %s" % (d.name, e))
                continue
            fr = fuse.new_frame()
            for k in JOINTS:
                if joints[k] is not None and conf[k] >= fuse.MIN_READ_CONF:
                    fr["j"][k] = crp.to_src(joints[k])
                    fr["c"][k] = conf[k]
            frames.append(fr)
        return frames


def finish_rounded(fr):
    """Torso consistency (hips centred on hipC, spine interpolated), then round to 2 decimals."""
    common.finish_torso(fr)
    return {k: (None if fr.get(k) is None else [round(fr[k][0], 2), round(fr[k][1], 2)]) for k in JOINTS}


def frame_from_fuse(fr):
    return finish_rounded({k: fr["j"][k] for k in JOINTS})


def pchip_frame(poses, ns, n, bad):
    """PCHIP in time from the nearest good frames on both sides; None when a side is missing."""
    from scipy.interpolate import PchipInterpolator
    i = ns.index(n)
    lo = [m for m in ns[:i] if m not in bad][-2:]
    hi = [m for m in ns[i + 1:] if m not in bad][:2]
    if not lo or not hi:
        return None
    ts = lo + hi
    out = {}
    for k in JOINTS:
        if any(not score._ok(poses[m].get(k)) for m in ts):
            return None
        fx = PchipInterpolator(ts, [poses[m][k][0] for m in ts])
        fy = PchipInterpolator(ts, [poses[m][k][1] for m in ts])
        out[k] = [float(fx(n)), float(fy(n))]
    return finish_rounded(out)


def similarity(src, dst):
    """Least-squares similarity (scale, rotation, translation) mapping src points onto dst."""
    s, d = np.array(src, float), np.array(dst, float)
    sm, dm = s.mean(0), d.mean(0)
    s0, d0 = s - sm, d - dm
    den = (s0 ** 2).sum()
    if den == 0:
        return None
    a = (s0[:, 0] * d0[:, 0] + s0[:, 1] * d0[:, 1]).sum() / den
    b = (s0[:, 0] * d0[:, 1] - s0[:, 1] * d0[:, 0]).sum() / den
    return a, b, sm, dm


def eye_snap(eye, cur):
    """Align eye-draft joints to the current frame on hipC, neck and shoulders."""
    anchors = ["hipC", "neck", "lShoulder", "rShoulder"]
    if any(not score._ok(eye.get(k)) or not score._ok(cur.get(k)) for k in anchors):
        return None
    t = similarity([eye[k] for k in anchors], [cur[k] for k in anchors])
    if t is None:
        return None
    a, b, sm, dm = t
    out = {}
    for k in JOINTS:
        if k in common.SPINE_T or k in ("lHip", "rHip"):
            continue  # not in the eye files: derived below
        if not score._ok(eye.get(k)):
            return None
        x, y = eye[k][0] - sm[0], eye[k][1] - sm[1]
        out[k] = [float(a * x - b * y + dm[0]), float(b * x + a * y + dm[1])]
    if not (score._ok(cur.get("lHip")) and score._ok(cur.get("rHip"))):
        return None
    out["lHip"], out["rHip"] = list(cur["lHip"]), list(cur["rHip"])  # fused detector hips ...
    common.finish_torso(out)  # ... translated onto the snapped hipC; spine interpolated
    return finish_rounded(out)


def load_eye(gid):
    with open(os.path.join(ROOT, "dance-data", "eye-draft", gid + ".json")) as f:
        return {int(k): v for k, v in json.load(f).items()}


def load_eye_fix(gid):
    """dance-data/eye-fix/<id>.json: {n: {joint: [x, y]}} read off upscaled source frames (source px).
    <id>.notes.json: {n: reason} written reasons for frames left in hand review."""
    d = os.path.join(ROOT, "dance-data", "eye-fix")
    out = [{}, {}]
    for i, name in enumerate((gid + ".json", gid + ".notes.json")):
        try:
            with open(os.path.join(d, name)) as f:
                out[i] = {(int(k) if k.isdigit() else k): v for k, v in json.load(f).items()}
        except OSError:
            pass
    return out


# ---- happy-dance legs (8.3) ---------------------------------------------------

def infer_happy_legs(poses, ns):
    """Knees on the hip-to-ankle segment at 0.5, pushed toward the facing by 0.1-0.25 torso with bounce."""
    p, _ = to_internal(poses)
    ok = [n for n in ns if all(score._ok(p[n].get(k)) for k in ("head", "hipC", "neck"))]
    if not ok:
        return 1.0
    torso = common.torso_length([p[n] for n in ok])
    face = np.sign(np.mean([p[n]["head"][0] - p[n]["hipC"][0] for n in ok])) or 1.0
    hy = np.array([p[n]["hipC"][1] for n in ok])
    span = max(hy.max() - hy.min(), 1e-6)
    for n in ns:
        fr = poses[n]
        if not score._ok(p[n].get("hipC")):
            continue
        bend = (p[n]["hipC"][1] - hy.min()) / span  # lower hip = more bend
        push = (0.10 + 0.15 * bend) * torso * face
        for side in ("l", "r"):
            h = p[n].get(side + "Hip")
            h = h if score._ok(h) else p[n]["hipC"]
            a = p[n].get(side + "Ankle")
            if score._ok(a):
                fr[side + "Knee"] = [round((h[0] + a[0]) / 2 + push, 2), round((h[1] + a[1]) / 2, 2)]
        fr["_inferred"] = ["lKnee", "rKnee"]
    return face


# ---- main --------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--ingest", default=common.default_ingest())
    ap.add_argument("--no-redetect", action="store_true")
    ap.add_argument("--rubric")
    args = ap.parse_args(argv)
    gid = args.id
    t0 = time.time()
    rubric_path = args.rubric or os.path.join(ROOT, "dance-data", "rubric", gid + ".json")
    with open(rubric_path) as f:
        rubric = json.load(f)
    kept = common.kept_frames(args.ingest, gid)
    ns = sorted(k[0] for k in kept)
    paths = {n: p for n, _d, p in kept}
    sel_dir = os.path.join(ROOT, "dance-data", "work", "select")
    cand_dir = os.path.join(sel_dir, "cand", gid)
    os.makedirs(cand_dir, exist_ok=True)

    # 1. candidates
    cands = build_candidates(gid, args.ingest, cand_dir)
    for c in cands:
        c["poses"] = copy_poses({int(n): fr for n, fr in c["poses"].items()})
        if gid == "happy-dance":
            infer_happy_legs(c["poses"], ns)
        c["auto"] = auto_pairs(gid, c["poses"], args.ingest)
        c["rep"] = evaluate(gid, c["poses"], rubric, ns, args.ingest, c["auto"])
    cands.sort(key=rank_key)
    winner = cands[0]
    table = []
    for c in cands:
        r = c["rep"]
        table.append({"name": c["name"], "rubricScore": r["score"], "passed": r["passed"],
                      "jumps": r["jump_count"], "coverage": round(c["fuse"]["coverage"], 3),
                      "meanConf": round(c["fuse"]["meanConf"], 3),
                      "agreement": None if c["fuse"].get("agreement") is None else round(c["fuse"]["agreement"], 4),
                      "jitter": None if c["fuse"]["jitter"] is None else round(c["fuse"]["jitter"], 4)})
    # per-detector raw table (from the winner's fuse run; same for every candidate)
    per_det = {d: {k: (None if v is None else round(v, 4) if isinstance(v, float) else v)
                   for k, v in m.items()} for d, m in winner["perDetector"].items()}
    print("%s winner %s score=%.3f jumps=%d" % (gid, winner["name"], winner["rep"]["score"],
                                                winner["rep"]["jump_count"]))

    # 2. ladder
    poses = copy_poses(winner["poses"])
    for n in ns:
        poses[n]["_source"] = "detector:" + winner["name"]
    ens = next(c for c in cands if c["mode"] == "ensemble" and c["smoother"] == winner["smoother"])
    torso = winner["rep"]["torso"]
    exempt = set(winner["rep"]["exempt_pairs"])
    eye = load_eye(gid)
    rungs = {"1": [], "2": [], "3": [], "4": [], "5": []}
    review = []
    redet = Redetector()
    import cv2

    def fails(n):
        return frame_failures(gid, poses, rubric, torso, exempt, n, ns)

    def try_set(n, newfr, rung, src, flag=False):
        old = dict(poses[n])
        before = len(fails(n))
        newfr = finish_rounded({k: newfr[k] for k in JOINTS})
        for k in JOINTS:
            poses[n][k] = newfr[k]
        poses[n]["_source"] = src
        if flag:
            poses[n]["_flag"] = True
        after = len(fails(n))
        if after < before:
            rungs[str(rung)].append({"n": n, "before": before, "after": after, "source": src})
            return True
        poses[n] = old
        return False

    for n in ns:
        f = fails(n)
        if not f:
            continue
        hard = any(r.startswith(("jump", "missing")) for r in f)
        # rung 1
        if try_set(n, ens["poses"][n], 1, "ensemble:" + ens["name"]):
            continue
        # rung 2
        if not args.no_redetect:
            img = cv2.imread(paths[n])
            box = skeleton_box(poses[n], 0.30, img.shape[1], img.shape[0])
            frames = redet.run(img, box)
            if frames:
                med = fuse.median_frame(frames, torso)
                if all(med["j"][k] is not None for k in JOINTS):
                    if try_set(n, frame_from_fuse(med), 2, "redetect"):
                        continue
        # rung 3 (per joint): PCHIP a missing joint from the nearest frames that have it
        miss = [r.split()[1] for r in f if r.startswith("missing")]
        if miss:
            from scipy.interpolate import PchipInterpolator
            newfr = {k: poses[n][k] for k in JOINTS}
            for k in miss:
                have = [m for m in ns if m != n and score._ok(poses[m].get(k))]
                lo = [m for m in have if m < n][-2:]
                hi = [m for m in have if m > n][:2]
                if lo and hi and hi[0] - lo[-1] <= MAX_HOLD_RUN + 2:
                    ts = lo + hi
                    newfr[k] = [round(float(PchipInterpolator(ts, [poses[m][k][d] for m in ts])(n)), 2)
                                for d in (0, 1)]
            if all(score._ok(newfr[k]) for k in miss) and try_set(n, newfr, 3, "pchip-joint"):
                continue
        # rung 3
        bad = {m for m in ns if fails(m)}
        pf = pchip_frame(poses, ns, n, bad)
        if hard and pf is not None and try_set(n, pf, 3, "pchip"):
            continue
        if hard:
            ef = eye_snap(eye.get(n, {}), poses[n]) if n in eye else None
            if ef is not None and try_set(n, ef, 4, "eye"):
                continue
            i = ns.index(n)
            run = 0
            for m in reversed(ns[:i]):
                if poses[m].get("_source") == "held":
                    run += 1
                else:
                    break
            if i > 0 and run < MAX_HOLD_RUN:
                prev = {k: poses[ns[i - 1]][k] for k in JOINTS}
                if try_set(n, prev, 5, "held", flag=True):
                    continue

    # 2b. eye-fix: hand-read joints override the listed joints (source "eye-fix", conf 0.5)
    eye_fix, review_notes = load_eye_fix(gid)
    for n, joints in eye_fix.items():
        if n not in poses:
            continue
        for k, v in joints.items():
            if k in JOINTS:
                poses[n][k] = [round(float(v[0]), 2), round(float(v[1]), 2)]
        torso_fixed = finish_rounded({k: poses[n][k] for k in JOINTS})
        for k in JOINTS:
            poses[n][k] = torso_fixed[k]
        poses[n]["_source"] = "eye-fix"
        poses[n]["_conf"] = 0.5
        rungs["4"].append({"n": n, "before": None, "after": None, "source": "eye-fix", "joints": sorted(joints)})

    # 3. final evaluation and hand-review list
    final = evaluate(gid, poses, rubric, ns, args.ingest)
    for n in ns:
        f = fails(n)
        if f:
            src = poses[n].get("_source", "")
            why = "; ".join(f)
            if n in review_notes:
                why += ". Reviewed by eye: " + review_notes[n]
            review.append({"n": n, "rung": src, "reason": why})
    for n in ns:
        if poses[n].get("_source") in ("eye", "held", "eye-fix"):
            if not any(r["n"] == n for r in review):
                review.append({"n": n, "rung": poses[n]["_source"],
                               "reason": "rung 4/5 frame (%s), pose predicates pass but the pose is not detected" % poses[n]["_source"]})
    # whole-sequence predicates that fail are reported at sequence level
    seq_fail = [{"name": p["name"], "value": p["value"], "check": p["check"],
                 "reason": review_notes.get("seq:" + p["name"], "")}
                for p in final["predicates"] if not p["passed"] and p["check"] not in score.PER_FRAME]

    out_poses = {str(n): {**{k: poses[n][k] for k in JOINTS},
                          **{k: v for k, v in poses[n].items() if k.startswith("_")}} for n in ns}
    os.makedirs(os.path.join(ROOT, "dance-data", "poses"), exist_ok=True)
    with open(os.path.join(ROOT, "dance-data", "poses", gid + ".json"), "w") as f:
        json.dump(out_poses, f, indent=1)
    side = {"id": gid, "winner": winner["name"], "winnerScoreBeforeLadder": winner["rep"]["score"],
            "table": table, "perDetector": per_det, "fuse": winner["fuse"],
            "swapLog": winner["swapLog"], "rungs": rungs, "handReview": review,
            "sequenceFailures": seq_fail, "final": {k: final[k] for k in
                                                    ("score", "passed", "jump_count", "jitter", "worst", "crossings",
                                                     "predicates", "exempt_jump_hits")},
            "wallSeconds": round(time.time() - t0, 1)}
    os.makedirs(sel_dir, exist_ok=True)
    with open(os.path.join(sel_dir, gid + ".json"), "w") as f:
        json.dump(side, f, indent=1)
    print("%s final score=%.3f passed=%s jumps=%d rungs=%s review=%d (%.0fs)"
          % (gid, final["score"], final["passed"], final["jump_count"],
             {k: len(v) for k, v in rungs.items()}, len(review), time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
