"""Build per-frame crops and upscales for the dance GIFs (plan section 2).

python -I scripts/dance/pose/make_crops.py --ids lawyer-morty,dancing,morty-dancing,happy-dance
Writes dance-data/work/crops/<id>.json, <id>/frame-NNNNNN.png and sheet-<id>.png
(lawyer-morty also gets a 1024 variant: <id>-1024.json, <id>-1024/, sheet-<id>-1024.png).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

TARGET = 0.72  # wanted figure share of the canvas long side (check allows 0.60-0.85)

# per GIF: border mode for areas outside the frame, fixed box x0/width override
CONFIG = {
    "lawyer-morty": {"border": "replicate"},
    "dancing": {"border": "replicate", "x0": 120, "w": 378},  # x<120 is Rick
    "morty-dancing": {"border": "white"},
    "happy-dance": {"border": "white"},
}


def smooth(vals, k=2):
    """Moving median then moving mean over +-k frames."""
    v = np.asarray(vals, float)
    n = len(v)
    med = np.array([np.median(v[max(0, i - k):i + k + 1]) for i in range(n)])
    return np.array([med[max(0, i - k):i + k + 1].mean() for i in range(n)])


def plan_boxes(gid, figs):
    """Return {n: (x0, y0, w, h)} in source pixels (may extend outside the frame)."""
    ns = sorted(figs)
    cfg = CONFIG[gid]
    cx = np.array([(figs[n][0] + figs[n][2]) / 2 for n in ns])
    cy = np.array([(figs[n][1] + figs[n][3]) / 2 for n in ns])
    longest = max(max(figs[n][2] - figs[n][0], figs[n][3] - figs[n][1]) for n in ns)
    size = int(np.ceil(longest / TARGET))
    w = cfg.get("w", size)
    h = size
    if gid == "lawyer-morty":
        cx, cy = smooth(cx), smooth(cy)  # tracked per frame
    else:
        cx = np.full(len(ns), cx.mean())
        cy = np.full(len(ns), cy.mean())
    boxes = {}
    for i, n in enumerate(ns):
        x0 = cfg["x0"] if "x0" in cfg else cx[i] - w / 2
        boxes[n] = (round(float(x0), 2), round(float(cy[i] - h / 2), 2), w, h)
    return boxes


def render(img, box, canvas, border):
    x0, y0, w, h = box
    scale = canvas / max(w, h)
    ow, oh = int(round(w * scale)), int(round(h * scale))
    M = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]], np.float64)
    if border == "white":
        out = cv2.warpAffine(img, M, (ow, oh), flags=cv2.INTER_LANCZOS4,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        fill = (255, 255, 255)
    else:
        out = cv2.warpAffine(img, M, (ow, oh), flags=cv2.INTER_LANCZOS4,
                             borderMode=cv2.BORDER_REPLICATE)
        fill = (int(out[0, 0, 0]), int(out[0, 0, 1]), int(out[0, 0, 2]))
    padx, pady = (canvas - ow) // 2, (canvas - oh) // 2
    out = cv2.copyMakeBorder(out, pady, canvas - oh - pady, padx, canvas - ow - padx,
                             cv2.BORDER_CONSTANT, value=fill)
    rec = {"x0": x0, "y0": y0, "w": w, "h": h, "scale": scale,
           "padX": padx, "padY": pady, "canvas": canvas}
    return out, rec


def sheet(items, figs, path, cols=8, tile=160):
    """Contact sheet; the green box is the estimated figure box."""
    tiles = []
    for n, img, rec in items:
        t = cv2.resize(img, (tile, tile), interpolation=cv2.INTER_AREA)
        cr = common.Crop.from_dict(rec)
        f = figs[n]
        a, b = cr.to_det([f[0], f[1]]), cr.to_det([f[2], f[3]])
        k = tile / rec["canvas"]
        cv2.rectangle(t, (int(a[0] * k), int(a[1] * k)), (int(b[0] * k), int(b[1] * k)), (0, 200, 0), 1)
        cv2.putText(t, str(n), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.full((tile, tile, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(path, np.vstack(rows))


def build(gid, ingest, outdir, canvas, figs, suffix=""):
    boxes = plan_boxes(gid, figs)
    frames = {n: p for n, _d, p in common.kept_frames(ingest, gid)}
    dirp = os.path.join(outdir, gid + suffix)
    os.makedirs(dirp, exist_ok=True)
    recs, items = [], []
    for n in sorted(boxes):
        img = cv2.imread(frames[n])
        out, rec = render(img, boxes[n], canvas, CONFIG[gid]["border"])
        cv2.imwrite(os.path.join(dirp, "frame-%06d.png" % n), out)
        rec = dict(n=n, **rec)
        recs.append(rec)
        items.append((n, out, rec))
    with open(os.path.join(outdir, gid + suffix + ".json"), "w") as f:
        json.dump(recs, f, indent=1)
    sp = os.path.join(outdir, "sheet-%s%s.png" % (gid, suffix))
    sheet(items, figs, sp)
    return sp


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", default="lawyer-morty,dancing,morty-dancing,happy-dance")
    p.add_argument("--ingest", default=common.default_ingest())
    p.add_argument("--out", default=os.path.join(common.repo_root(), "dance-data", "work", "crops"))
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    for gid in a.ids.split(","):
        figs = common.figure_boxes(gid, a.ingest)
        print(build(gid, a.ingest, a.out, 640, figs))
        if gid == "lawyer-morty":
            print(build(gid, a.ingest, a.out, 1024, figs, "-1024"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
