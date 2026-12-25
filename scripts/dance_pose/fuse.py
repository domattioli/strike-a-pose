"""Fuse the raw detector outputs of one GIF into one smoothed pose sequence (plan: dance-data/PLAN.md, 5 and 6).

python -I scripts/dance/pose/fuse.py --id <id> --detectors yolo,vitpose,rtmpose,mediapipe \
    [--mode ensemble|single:<det>] [--smoother savgol|oneeuro] [--window N] \
    --out dance-data/work/fused/<id>.json [--poses-out dance-data/work/fused/<id>.poses.json]

Order of operations (plan 5): flip merge per detector, L/R layers 1 to 3 per detector, cross-detector
confidence-weighted median, L/R layers 2 and 3 again on the ensemble, outlier rejection, PCHIP gap fill
(<= 3 frames), smoothing, bone-length fix. Everything runs per segment; segments are split at exempt
frames (known source jumps plus the automatic image-difference detection from score.py), so no filter
window crosses a source jump. All coordinates stay in source pixels. Distances are in torso units.
"""
import argparse
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import common  # noqa: E402

JOINTS = common.JOINTS
MIN_READ_CONF = 0.15       # readings below this are treated as missing
FLIP_DISAGREE = 0.2        # torso, plain vs flip (5.1 step 1)
AGREE_TOL = 0.2            # torso, detector vs median (5.1)
SWAP_RATIO = 0.6           # layer 2: swap when swapped cost < 0.6 x kept cost
SIGN_EPS = 0.05            # torso; shoulder |dx| below this has no side
OUTLIER_JUMP = 0.5         # torso (5.4)
OUTLIER_QUIET = 0.15       # torso (5.4)
MAX_REJECT_RUN = 3
MAX_FILL = 3
BONE_DEV = 0.35
BONE_MIN_FRAC = 0.8
FLICKER_MIN = 4
# hips are decided with the leg chain (a hip swap follows the knee/ankle swap)
CHAINS = [("lShoulder", "lElbow", "lWrist"), ("lHip", "lKnee", "lAnkle")]
PAIR_OF = {"lShoulder": "rShoulder", "lElbow": "rElbow", "lWrist": "rWrist",
           "lHip": "rHip", "lKnee": "rKnee", "lAnkle": "rAnkle"}
ALL_L = list(PAIR_OF)
NEIGHBOURS = {
    "head": ["neck"], "neck": ["head", "lShoulder", "rShoulder", "hipC"],
    "lShoulder": ["neck", "lElbow"], "rShoulder": ["neck", "rElbow"],
    "lElbow": ["lShoulder", "lWrist"], "rElbow": ["rShoulder", "rWrist"],
    "lWrist": ["lElbow"], "rWrist": ["rElbow"],
    "hipC": ["neck", "lKnee", "rKnee"], "lKnee": ["lHip", "lAnkle"], "rKnee": ["rHip", "rAnkle"],
    "lAnkle": ["lKnee"], "rAnkle": ["rKnee"],
    # spine is interpolated from neck and hipC (re-derived after smoothing), hips ride with hipC
    "spineU": ["neck", "spineL"], "spineL": ["spineU", "hipC"],
    "lHip": ["hipC", "lKnee"], "rHip": ["hipC", "rKnee"],
}
# bone groups: (parent, child) top-down; l/r pooled for the median length
BONE_GROUPS = {
    "upperArm": [("lShoulder", "lElbow"), ("rShoulder", "rElbow")],
    "foreArm": [("lElbow", "lWrist"), ("rElbow", "rWrist")],
    "thigh": [("lHip", "lKnee"), ("rHip", "rKnee")],
    "shin": [("lKnee", "lAnkle"), ("rKnee", "rAnkle")],
}
BONE_ORDER = ["upperArm", "foreArm", "thigh", "shin"]
WINDOW_BY_ID = {"lawyer-morty": 7}
DEFAULT_WINDOW = 5
# facing prior ranges (plan 6 layer 3): frames where the prior applies
LM_RAISED = (40, 55)


# ---- helpers ----------------------------------------------------------------

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def new_frame():
    return {"j": {k: None for k in JOINTS}, "c": {k: 0.0 for k in JOINTS}}


def copy_frame(fr):
    return {"j": {k: (None if v is None else list(v)) for k, v in fr["j"].items()},
            "c": dict(fr["c"])}


def swap_pair(fr, a):
    b = PAIR_OF[a]
    fr["j"][a], fr["j"][b] = fr["j"][b], fr["j"][a]
    fr["c"][a], fr["c"][b] = fr["c"][b], fr["c"][a]


def swap_chain(fr, chain):
    for a in chain:
        swap_pair(fr, a)


def swap_all(fr):
    for chain in CHAINS:
        swap_chain(fr, chain)


# ---- loading ----------------------------------------------------------------

def load_raw(path):
    """Return {n: {"plain": rec, "flip": rec}} from a raw detector file."""
    with open(path) as f:
        recs = json.load(f)
    out = {}
    for r in recs:
        out.setdefault(int(r["n"]), {})[r.get("variant", "plain")] = r
    return out


def rec_frame(rec):
    fr = new_frame()
    if rec is None:
        return fr
    for k in JOINTS:
        p = rec["joints"].get(k)
        c = rec["conf"].get(k) or 0.0
        if p is not None and c >= MIN_READ_CONF:
            fr["j"][k] = [float(p[0]), float(p[1])]
            fr["c"][k] = float(c)
    return fr


def estimate_torso(raws):
    js = []
    for raw in raws.values():
        for v in raw.values():
            if "plain" in v:
                js.append(rec_frame(v["plain"])["j"])
    t = common.torso_length([j for j in js])
    return t if t else 50.0


# ---- step 1: flip merge, layer 1 ---------------------------------------------

def _shoulder_sign(fr, torso):
    a, b = fr["j"]["lShoulder"], fr["j"]["rShoulder"]
    if a is None or b is None:
        return 0
    dx = (a[0] - b[0]) / torso
    return 0 if abs(dx) < SIGN_EPS else (1 if dx > 0 else -1)


def merge_flip(plain, flip, torso):
    """Merge two frames per joint (5 step 1). Returns (frame, lrUncertain)."""
    sp, sf = _shoulder_sign(plain, torso), _shoulder_sign(flip, torso)
    uncertain = bool(sp and sf and sp != sf)
    out = new_frame()
    for k in JOINTS:
        a, b = plain["j"][k], flip["j"][k]
        ca, cb = plain["c"][k], flip["c"][k]
        if a is None and b is None:
            continue
        if a is None or b is None:
            p, c = (a, ca) if b is None else (b, cb)
            out["j"][k], out["c"][k] = list(p), c
        elif dist(a, b) / torso > FLIP_DISAGREE:
            p, c = (a, ca) if ca >= cb else (b, cb)
            out["j"][k], out["c"][k] = list(p), c / 2.0
        else:
            w = ca + cb
            if w <= 0:
                ca = cb = 1.0
                w = 2.0
            out["j"][k] = [(a[0] * ca + b[0] * cb) / w, (a[1] * ca + b[1] * cb) / w]
            out["c"][k] = (plain["c"][k] + flip["c"][k]) / 2.0
    return out, uncertain


def merge_detector(raw, ns, torso):
    """Return ({n: frame}, set of lrUncertain frames) for one detector."""
    series, unc = {}, set()
    for n in ns:
        v = raw.get(n, {})
        fr, u = merge_flip(rec_frame(v.get("plain")), rec_frame(v.get("flip")), torso)
        series[n] = fr
        if u:
            unc.add(n)
    return series, unc


# ---- step 2: cross-detector median -------------------------------------------

def median_frame(frames, torso):
    """Confidence-weighted coordinate-wise median of several frames (5.1)."""
    out = new_frame()
    for k in JOINTS:
        reads = [(f["j"][k], f["c"][k]) for f in frames if f["j"][k] is not None]
        if not reads:
            continue
        xs, ys = [], []
        for p, c in reads:
            copies = max(1, int(round(4 * c)))
            xs += [p[0]] * copies
            ys += [p[1]] * copies
        m = [float(np.median(xs)), float(np.median(ys))]
        agree = sum(1 for p, _c in reads if dist(p, m) / torso <= AGREE_TOL)
        out["j"][k] = m
        out["c"][k] = float(np.mean([c for _p, c in reads])) * agree / len(reads)
    return out


# ---- segments ---------------------------------------------------------------

def make_segments(ns, exempt_pairs):
    """Split the sorted frame list wherever (a, b) is an exempt pair."""
    segs, cur = [], []
    ex = set(exempt_pairs)
    for i, n in enumerate(ns):
        if cur and (cur[-1], n) in ex:
            segs.append(cur)
            cur = []
        cur.append(n)
    if cur:
        segs.append(cur)
    return segs


# ---- left/right layers 2 and 3 ----------------------------------------------

def _chain_cost(fr, ref, chain):
    kept = swapped = 0.0
    used = 0
    for a in chain:
        b = PAIR_OF[a]
        for j, o in ((a, b), (b, a)):
            cur, alt, r = fr["j"][j], fr["j"][o], ref.get(j)
            if cur is None or alt is None or r is None:
                continue
            kept += (cur[0] - r[0]) ** 2 + (cur[1] - r[1]) ** 2
            swapped += (alt[0] - r[0]) ** 2 + (alt[1] - r[1]) ** 2
            used += 1
    return kept, swapped, used


def layer2(series, segments, log, tag):
    """Temporal chain assignment against the previous frame (6 layer 2)."""
    for seg in segments:
        ref = {}
        for n in seg:
            fr = series[n]
            done = []
            for chain in CHAINS:
                kept, swapped, used = _chain_cost(fr, ref, chain)
                if used >= 2 and swapped < SWAP_RATIO * kept:
                    swap_chain(fr, chain)
                    done.append(chain[0][1:].lower() + "-chain")
            if done:
                log.append({"frame": n, "pairs": done, "layer": 2, "source": tag})
            for k, p in fr["j"].items():
                if p is not None:
                    ref[k] = p


def prior_vote(gid, n, fr, torso):
    """+1 when the frame agrees with the per-GIF facing prior, -1 when mirrored, 0 for no opinion."""
    j = fr["j"]
    if gid == "lawyer-morty":
        if not (LM_RAISED[0] <= n <= LM_RAISED[1]) or j["head"] is None:
            return 0
        r, l, h = j["rWrist"], j["lWrist"], j["head"]
        r_up = r is not None and r[1] < h[1]
        l_up = l is not None and l[1] < h[1]
        # anatomical labels: Morty faces the camera, so the raised arm on screen right is his LEFT arm
        if l_up and not r_up:
            return 1
        if r_up and not l_up:
            return -1
        return 0
    if gid in ("dancing", "morty-dancing", "happy-dance"):
        # anatomical: the dancer faces (3/4) the camera, so his left shoulder is on screen right
        return _shoulder_sign(fr, torso)  # lShoulder.x > rShoulder.x
    return 0


def layer3(series, segments, gid, torso, log, tag):
    """Facing prior, segment level only (6 layer 3)."""
    for seg in segments:
        votes = sum(prior_vote(gid, n, series[n], torso) for n in seg)
        if votes < 0:
            for n in seg:
                swap_all(series[n])
            log.append({"frame": seg[0], "frameEnd": seg[-1], "pairs": ["all"], "layer": 3,
                        "source": tag, "note": "segment flipped by facing prior (votes %d)" % votes})
    if gid == "happy-dance":
        _flicker(series, segments, torso, log, tag)


def _flicker(series, segments, torso, log, tag):
    """happy-dance: shoulder side must hold for runs of at least FLICKER_MIN frames."""
    for seg in segments:
        runs, last = [], 0
        for n in seg:
            s = _shoulder_sign(series[n], torso)
            if s == 0:
                s = last
            if runs and runs[-1][0] == s:
                runs[-1][2].append(n)
            else:
                runs.append([s, s, [n]])
            last = s
        for i in range(1, len(runs) - 1):
            s, _s, frames = runs[i]
            if s and len(frames) < FLICKER_MIN and runs[i - 1][0] == runs[i + 1][0] != s:
                for n in frames:
                    swap_all(series[n])
                log.append({"frame": frames[0], "frameEnd": frames[-1], "pairs": ["all"], "layer": 3,
                            "source": tag, "note": "short facing run flipped"})


def fix_lr(series, segments, gid, torso, log, tag):
    layer2(series, segments, log, tag)
    layer3(series, segments, gid, torso, log, tag)


# ---- steps 4 and 5: outliers and gap fill ------------------------------------

def reject_outliers(series, segments, torso):
    """Null joints that jump while their neighbours stay quiet (5 step 4). Returns count.

    A joint is compared with its last accepted position; after MAX_REJECT_RUN rejections in a row
    the new position is accepted (a real step that the neighbours simply did not follow).
    """
    count = 0
    for seg in segments:
        last_good, run = {}, {}
        prev_raw = None
        for n in seg:
            fr = series[n]
            raw = copy_frame(fr)
            for k in JOINTS:
                p, q = raw["j"][k], last_good.get(k)
                if p is None:
                    continue
                reject = False
                if q is not None and prev_raw is not None and dist(p, q) / torso > OUTLIER_JUMP:
                    quiet = True
                    for nb in NEIGHBOURS[k]:
                        a, b = raw["j"][nb], prev_raw["j"][nb]
                        if a is not None and b is not None and dist(a, b) / torso >= OUTLIER_QUIET:
                            quiet = False
                    reject = quiet and run.get(k, 0) < MAX_REJECT_RUN
                if reject:
                    fr["j"][k], fr["c"][k] = None, 0.0
                    run[k] = run.get(k, 0) + 1
                    count += 1
                else:
                    run[k] = 0
                    last_good[k] = p
            prev_raw = raw
    return count


def fill_gaps(series, segments):
    """PCHIP across runs of at most MAX_FILL null frames (5 step 5). Returns filled count."""
    from scipy.interpolate import PchipInterpolator
    filled = 0
    for seg in segments:
        t = np.arange(len(seg), dtype=float)
        for k in JOINTS:
            vals = [series[n]["j"][k] for n in seg]
            idx = [i for i, v in enumerate(vals) if v is not None]
            if len(idx) < 2:
                continue
            fx = PchipInterpolator(t[idx], [vals[i][0] for i in idx])
            fy = PchipInterpolator(t[idx], [vals[i][1] for i in idx])
            i = 0
            while i < len(seg):
                if vals[i] is not None:
                    i += 1
                    continue
                j = i
                while j < len(seg) and vals[j] is None:
                    j += 1
                if i > 0 and j < len(seg) and (j - i) <= MAX_FILL:
                    c = 0.5 * min(series[seg[i - 1]]["c"][k], series[seg[j]]["c"][k])
                    for m in range(i, j):
                        series[seg[m]]["j"][k] = [float(fx(m)), float(fy(m))]
                        series[seg[m]]["c"][k] = max(c, 0.1)
                        filled += 1
                i = j
    return filled


# ---- step 6: smoothing -------------------------------------------------------

def _wpoly(t, y, w, i, order):
    x = t - t[i]
    deg = min(order, len(t) - 1)
    V = np.vander(x, deg + 1, increasing=True)
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(V * sw[:, None], y * sw, rcond=None)
    return float(coef[0])


def savgol_series(vals, weights, window, order=2):
    """Confidence-weighted local polynomial fit (a weighted Savitzky-Golay). vals: list of float|None."""
    n = len(vals)
    half = window // 2
    out = list(vals)
    for i in range(n):
        if vals[i] is None:
            continue
        lo, hi = max(0, i - half), min(n, i + half + 1)
        idx = [m for m in range(lo, hi) if vals[m] is not None]
        if len(idx) < order + 1:
            continue
        t = np.array(idx, dtype=float)
        y = np.array([vals[m] for m in idx])
        w = np.array([max(weights[m], 0.05) for m in idx])
        out[i] = _wpoly(t, y, w, idx.index(i), order)
    return out


def _alpha(cutoff, fps):
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau * fps)


def one_euro_pass(vals, fps, mincut=1.0, beta=0.05, dcut=1.0):
    out = [vals[0]]
    dx_prev = 0.0
    for i in range(1, len(vals)):
        dx = (vals[i] - vals[i - 1]) * fps
        a_d = _alpha(dcut, fps)
        dx_hat = a_d * dx + (1 - a_d) * dx_prev
        a = _alpha(mincut + beta * abs(dx_hat), fps)
        out.append(a * vals[i] + (1 - a) * out[-1])
        dx_prev = dx_hat
    return out


def oneeuro_series(vals, fps, scale):
    """One-Euro forward, then backward over the result to cancel the lag. Works on valid stretches."""
    out = list(vals)
    i, n = 0, len(vals)
    while i < n:
        if vals[i] is None:
            i += 1
            continue
        j = i
        while j < n and vals[j] is not None:
            j += 1
        if j - i >= 2:
            seg = [v / scale for v in vals[i:j]]
            fwd = one_euro_pass(seg, fps)
            bwd = one_euro_pass(fwd[::-1], fps)[::-1]
            out[i:j] = [v * scale for v in bwd]
        i = j
    return out


def smooth(series, segments, method, window, fps, torso):
    for seg in segments:
        for k in JOINTS:
            for d in (0, 1):
                vals = [None if series[n]["j"][k] is None else series[n]["j"][k][d] for n in seg]
                if all(v is None for v in vals):
                    continue
                if method == "oneeuro":
                    new = oneeuro_series(vals, fps, torso)
                else:
                    w = [series[n]["c"][k] for n in seg]
                    w_win = window if window <= len(seg) else (len(seg) if len(seg) % 2 else len(seg) - 1)
                    new = savgol_series(vals, w, max(w_win, 1)) if w_win >= 3 else vals
                for n, v in zip(seg, new):
                    if v is not None:
                        series[n]["j"][k][d] = float(v)


# ---- step 7: bone lengths ----------------------------------------------------

def bone_lengths(series):
    out = {}
    for name, bones in BONE_GROUPS.items():
        ds = []
        for fr in series.values():
            for a, b in bones:
                if fr["j"][a] is not None and fr["j"][b] is not None:
                    ds.append(dist(fr["j"][a], fr["j"][b]))
        if ds:
            out[name] = statistics.median(ds)
    ws = [dist(fr["j"]["lShoulder"], fr["j"]["rShoulder"]) for fr in series.values()
          if fr["j"]["lShoulder"] is not None and fr["j"]["rShoulder"] is not None]
    if ws:
        out["shoulderWidth"] = statistics.median(ws)
    hw = [dist(fr["j"]["lHip"], fr["j"]["rHip"]) for fr in series.values()
          if fr["j"]["lHip"] is not None and fr["j"]["rHip"] is not None]
    if hw:
        out["hipWidth"] = statistics.median(hw)
    return out


def _fix_len(parent, child, med):
    """New child position along its current direction, or None when within tolerance."""
    L = dist(parent, child)
    if L == 0:
        return None
    if L > (1 + BONE_DEV) * med:
        target = med
    elif L < (1 - BONE_DEV) * med:
        target = BONE_MIN_FRAC * med
    else:
        return None
    s = target / L
    return [parent[0] + (child[0] - parent[0]) * s, parent[1] + (child[1] - parent[1]) * s]


def fix_bones(series):
    """Pull over-long or collapsed bones back toward the per-GIF median (5 step 7). Returns count."""
    for fr in series.values():  # hips ride with hipC before any length is measured
        common.recenter_hips(fr["j"])
    lens = bone_lengths(series)
    count = 0
    for fr in series.values():
        j = fr["j"]
        if "shoulderWidth" in lens and j["lShoulder"] is not None and j["rShoulder"] is not None:
            mid = [(j["lShoulder"][0] + j["rShoulder"][0]) / 2, (j["lShoulder"][1] + j["rShoulder"][1]) / 2]
            half = lens["shoulderWidth"] / 2
            for a, b in (("lShoulder", "rShoulder"), ("rShoulder", "lShoulder")):
                tmp = _fix_len(mid, j[a], half)
                if tmp is not None:
                    j[a] = tmp
                    count += 1
        if "hipWidth" in lens and j["lHip"] is not None and j["rHip"] is not None:
            mid = [(j["lHip"][0] + j["rHip"][0]) / 2, (j["lHip"][1] + j["rHip"][1]) / 2]
            half = lens["hipWidth"] / 2
            for a in ("lHip", "rHip"):
                tmp = _fix_len(mid, j[a], half)
                if tmp is not None:
                    j[a] = tmp
                    count += 1
            common.recenter_hips(j)  # width fix is symmetric about mid, which already equals hipC
        for name in BONE_ORDER:
            if name not in lens:
                continue
            for a, b in BONE_GROUPS[name]:
                if j[a] is None or j[b] is None:
                    continue
                new = _fix_len(j[a], j[b], lens[name])
                if new is not None:
                    j[b] = new
                    count += 1
    return count


# ---- metrics ----------------------------------------------------------------

def mean_disp(a, b, torso):
    ds = [dist(a["j"][k], b["j"][k]) / torso for k in JOINTS if a["j"][k] is not None and b["j"][k] is not None]
    return sum(ds) / len(ds) if ds else None


def jitter(series, ns, torso, exempt):
    vals = []
    for a, b in zip(ns, ns[1:]):
        if (a, b) in exempt:
            continue
        d = mean_disp(series[a], series[b], torso)
        if d is not None:
            vals.append(d)
    return statistics.median(vals) if vals else None


def series_metrics(series, ns, torso, exempt, median=None):
    full = [n for n in ns if all(series[n]["j"][k] is not None and series[n]["c"][k] >= common.CONF_MIN
                                 for k in JOINTS)]
    confs = [series[n]["c"][k] for n in full for k in JOINTS]
    m = {"coverage": len(full) / len(ns) if ns else 0.0,
         "meanConf": float(np.mean(confs)) if confs else 0.0,
         "jitter": jitter(series, ns, torso, exempt)}
    if median is not None:
        ds = [dist(series[n]["j"][k], median[n]["j"][k]) / torso for n in ns for k in JOINTS
              if series[n]["j"][k] is not None and median[n]["j"][k] is not None]
        m["agreement"] = float(np.mean(ds)) if ds else None
    return m


# ---- driver ----------------------------------------------------------------

def run_fusion(gid, raws, ns, torso, mode="ensemble", smoother="savgol", window=None, fps=15.0,
               exempt_pairs=(), auto_pairs_fn=None):
    """raws: {detector: {n: {"plain": rec, "flip": rec}}}. Returns the output dict."""
    dets = list(raws)
    log = []
    merged, unc = {}, {}
    for d in dets:
        merged[d], unc[d] = merge_detector(raws[d], ns, torso)
        for n in sorted(unc[d]):
            log.append({"frame": n, "pairs": ["shoulders"], "layer": 1, "source": d, "note": "lrUncertain"})

    pre = {n: median_frame([merged[d][n] for d in dets], torso) for n in ns}
    pairs = set(exempt_pairs)
    if auto_pairs_fn is not None:
        pairs |= set(auto_pairs_fn(pre))
    segments = make_segments(ns, pairs)

    raw_metrics_src = {d: copy_frame_series(merged[d]) for d in dets}
    for d in dets:
        fix_lr(merged[d], segments, gid, torso, log, d)
    med = {n: median_frame([merged[d][n] for d in dets], torso) for n in ns}

    if mode.startswith("single:"):
        det = mode.split(":", 1)[1]
        if det not in merged:
            raise SystemExit("single mode detector %s not in --detectors" % det)
        base = {n: copy_frame(merged[det][n]) for n in ns}
    else:
        base = med
    base = {n: copy_frame(fr) for n, fr in base.items()}
    fix_lr(base, segments, gid, torso, log, "ensemble" if mode == "ensemble" else mode)

    rejected = reject_outliers(base, segments, torso)
    filled = fill_gaps(base, segments)
    win = window or WINDOW_BY_ID.get(gid, DEFAULT_WINDOW)
    smooth(base, segments, smoother, win, fps, torso)
    fixed = fix_bones(base)
    for fr in base.values():  # spine = straight interpolation of the final neck -> hipC, conf = min(neck, hipC)
        common.derive_spine(fr["j"], fr["c"])

    metrics = {}
    for d in dets:
        m = series_metrics(raw_metrics_src[d], ns, torso, pairs, med)
        m["lrUncertainFrames"] = len(unc[d])
        metrics[d] = m
    final = series_metrics(base, ns, torso, pairs, med)
    final.update({"outliersRejected": rejected, "gapsFilled": filled, "bonesFixed": fixed,
                  "segments": [[s[0], s[-1]] for s in segments], "smoother": smoother, "window": win})
    metrics["_final"] = final
    return {"base": base, "swapLog": log, "metrics": metrics, "segments": segments}


def copy_frame_series(s):
    return {n: copy_frame(fr) for n, fr in s.items()}


def out_obj(res, ns, gid, mode, dets):
    poses, conf = {}, {}
    for n in ns:
        fr = res["base"][n]
        poses[str(n)] = {k: (None if fr["j"][k] is None else [round(fr["j"][k][0], 2), round(fr["j"][k][1], 2)])
                         for k in JOINTS}
        conf[str(n)] = {k: round(fr["c"][k], 3) for k in JOINTS}
    return {"id": gid, "mode": mode, "detectors": dets, "poses": poses, "conf": conf,
            "swapLog": res["swapLog"], "metrics": res["metrics"]}


def main(argv=None):
    root = common.repo_root()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--detectors", required=True, help="comma separated, e.g. yolo,vitpose")
    ap.add_argument("--mode", default="ensemble")
    ap.add_argument("--smoother", choices=["savgol", "oneeuro"], default="savgol")
    ap.add_argument("--window", type=int)
    ap.add_argument("--raw-dir", default=os.path.join(root, "dance-data", "work", "raw"))
    ap.add_argument("--ingest", default=common.default_ingest())
    ap.add_argument("--out", required=True)
    ap.add_argument("--poses-out")
    args = ap.parse_args(argv)

    dets = [d for d in args.detectors.split(",") if d]
    if not (args.mode == "ensemble" or args.mode.startswith("single:")):
        ap.error("--mode must be ensemble or single:<detector>")
    raws = {d: load_raw(os.path.join(args.raw_dir, d, args.id + ".json")) for d in dets}
    try:
        kept = common.kept_frames(args.ingest, args.id)
        ns = [n for n, _d, _p in kept]
        delays = [d for _n, d, _p in kept if d]
        fps = 1000.0 / statistics.median(delays) if delays else 15.0
    except (OSError, ValueError, KeyError):
        ns = sorted({n for r in raws.values() for n in r})
        fps = 15.0
    ns = sorted(ns)
    torso = estimate_torso(raws)

    import score
    known = score.KNOWN_EXEMPT.get(args.id, [])
    ks = set(known)
    known_pairs = {(a, b) for a, b in zip(ns, ns[1:]) if a in ks or b in ks}
    known_pairs |= {tuple(q) for q in score.KNOWN_EXEMPT_PAIRS.get(args.id, [])}
    fdir = os.path.join(os.path.dirname(os.path.abspath(args.ingest)), "frames", args.id)

    def auto_fn(pre):
        if not os.path.isdir(fdir):
            return set()
        return score.source_jump_pairs(ns, fdir, {n: {"hipC": pre[n]["j"]["hipC"]} for n in ns})

    res = run_fusion(args.id, raws, ns, torso, args.mode, args.smoother, args.window, fps,
                     known_pairs, auto_fn)
    obj = out_obj(res, ns, args.id, args.mode, dets)
    obj["torso"] = torso
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(obj, f, indent=1)
    if args.poses_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.poses_out)), exist_ok=True)
        with open(args.poses_out, "w") as f:
            json.dump(obj["poses"], f)
    fm = obj["metrics"]["_final"]
    print("%s mode=%s frames=%d segments=%d swaps=%d coverage=%.2f jitter=%s outliers=%d filled=%d bones=%d"
          % (args.id, args.mode, len(ns), len(fm["segments"]), len(obj["swapLog"]), fm["coverage"],
             "%.3f" % fm["jitter"] if fm["jitter"] is not None else "n/a",
             fm["outliersRejected"], fm["gapsFilled"], fm["bonesFixed"]))
    for d in dets:
        m = obj["metrics"][d]
        print("  %-9s coverage=%.2f meanConf=%.2f jitter=%s agreement=%s lrUncertain=%d"
              % (d, m["coverage"], m["meanConf"], "%.3f" % m["jitter"] if m["jitter"] is not None else "n/a",
                 "%.3f" % m["agreement"] if m.get("agreement") is not None else "n/a", m["lrUncertainFrames"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
