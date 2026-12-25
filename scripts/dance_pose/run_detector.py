"""Run one pose detector on the per-frame crops of one GIF (plan: dance-data/PLAN.md, section 3).

python -I scripts/dance/pose/run_detector.py --detector {mediapipe,yolo,vitpose,rtmpose} --id <id> \
    --crops dance-data/work/crops/<id>.json --out dance-data/work/raw/<detector>/<id>.json

Output: a flat list of records, two per kept frame (variant "plain" and "flip").
Flip records come from the horizontally flipped crop, un-flipped and l/r swapped.
All coordinates are source pixels. Exit non-zero when the frame set differs from ingest.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402

MP_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task")
MODEL_DIR = os.path.join(common.repo_root(), "dance-data", "work", "models")


def null_result():
    return {name: None for name in common.JOINTS}, {name: 0.0 for name in common.JOINTS}, "none", None


class MediaPipeDetector:
    name = "mediapipe"

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        path = os.path.join(MODEL_DIR, "pose_landmarker_heavy.task")
        if not os.path.isfile(path):
            import urllib.request
            os.makedirs(MODEL_DIR, exist_ok=True)
            urllib.request.urlretrieve(MP_MODEL_URL, path)
        opts = vision.PoseLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=path,
                                         delegate=mpp.BaseOptions.Delegate.CPU),
            running_mode=vision.RunningMode.IMAGE, num_poses=1,
            min_pose_detection_confidence=0.2, min_pose_presence_confidence=0.2,
            min_tracking_confidence=0.2)
        self.mp = mp
        self.lm = vision.PoseLandmarker.create_from_options(opts)

    def detect(self, bgr, hint=None):
        """Return (joints, conf, headRule, bbox) in canvas pixels; bbox = [x0,y0,x1,y1] or None."""
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        res = self.lm.detect(img)
        if not res.pose_landmarks:
            return null_result()
        kp = [[p.x * w, p.y * h, max(0.0, min(1.0, p.visibility if p.visibility is not None else 0.0))]
              for p in res.pose_landmarks[0]]
        joints, conf, rule = common.map_mediapipe33(kp)
        return joints, conf, rule, None


class YoloDetector:
    name = "yolo"

    def __init__(self):
        from ultralytics import YOLO
        path = os.path.join(MODEL_DIR, "yolo11x-pose.pt")
        os.makedirs(MODEL_DIR, exist_ok=True)
        if not os.path.isfile(path):
            # ultralytics downloads into the cwd, so run the download from the model dir
            old = os.getcwd()
            os.chdir(MODEL_DIR)
            try:
                YOLO("yolo11x-pose.pt")
            finally:
                os.chdir(old)
        self.model = YOLO(path)

    def detect(self, bgr, hint=None):
        h, w = bgr.shape[:2]
        res = self.model.predict(bgr, conf=0.05, iou=0.5, imgsz=max(h, w), augment=False,
                                 classes=[0], verbose=False, device="cpu")[0]
        if res.boxes is None or len(res.boxes) == 0:
            return null_result()
        boxes = res.boxes.xyxy.cpu().numpy()
        centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)
        i = int(np.argmin(np.hypot(centres[:, 0] - w / 2, centres[:, 1] - h / 2)))
        xy = res.keypoints.xy.cpu().numpy()[i]
        kc = res.keypoints.conf
        kc = kc.cpu().numpy()[i] if kc is not None else np.ones(len(xy))
        kp = [[float(x), float(y), float(max(0.0, min(1.0, c)))] for (x, y), c in zip(xy, kc)]
        joints, conf, rule = common.map_coco17(kp)
        return joints, conf, rule, [float(v) for v in boxes[i]]


def coco_result(xy, sc, box):
    kp = [[float(x), float(y), float(max(0.0, min(1.0, c)))] for (x, y), c in zip(xy, sc)]
    joints, conf, rule = common.map_coco17(kp)
    return joints, conf, rule, [float(v) for v in box]


class VitPoseDetector:
    """Top-down ViTPose. hint = person box [x0,y0,x1,y1] in canvas pixels, else the whole canvas."""
    name = "vitpose"
    REPO = "usyd-community/vitpose-plus-base"

    def __init__(self):
        import torch
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(self.REPO)
        self.model = VitPoseForPoseEstimation.from_pretrained(self.REPO).eval()

    def detect(self, bgr, hint=None):
        from PIL import Image
        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = hint if hint is not None else [0, 0, w, h]
        boxes = [[[float(x0), float(y0), float(x1 - x0), float(y1 - y0)]]]  # COCO xywh
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        inputs = self.proc(img, boxes=boxes, return_tensors="pt")
        with self.torch.no_grad():
            out = self.model(**inputs, dataset_index=self.torch.tensor([0]))  # 0 = COCO experts
        res = self.proc.post_process_pose_estimation(out, boxes=boxes)[0][0]
        return coco_result(res["keypoints"].numpy(), res["scores"].numpy(), [x0, y0, x1, y1])


class RtmPoseDetector:
    """rtmlib Body (RTMDet + RTMPose-l). Own detector first; on a miss run RTMPose on the hint/canvas box."""
    name = "rtmpose"

    def __init__(self):
        from rtmlib import Body
        self.body = Body(mode="performance", backend="onnxruntime", device="cpu")

    def detect(self, bgr, hint=None):
        h, w = bgr.shape[:2]
        fallback = list(hint) if hint is not None else [0.0, 0.0, float(w), float(h)]
        boxes = self.body.det_model(bgr)
        if boxes is not None and len(boxes) > 0:
            cx, cy = (fallback[0] + fallback[2]) / 2, (fallback[1] + fallback[3]) / 2
            d = [np.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy) for b in boxes]
            box = [float(v) for v in boxes[int(np.argmin(d))][:4]]
        else:
            box = fallback
        kp, sc = self.body.pose_model(bgr, bboxes=[box])
        return coco_result(kp[0], sc[0], box)


def joint_bbox(joints):
    pts = [p for p in joints.values() if p is not None]
    if not pts:
        return None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def make_record(n, variant, det_name, out, crop, canvas):
    joints, conf, rule, box = out
    if variant == "flip":
        joints, conf = common.unflip_joints(joints, conf, canvas)
        if box is not None:
            box = [canvas - box[2], box[1], canvas - box[0], box[3]]
    if box is None:
        box = joint_bbox(joints)
    src_joints = {k: (None if v is None else [round(c, 2) for c in crop.to_src(v)])
                  for k, v in joints.items()}
    if box is None:
        bbox = [0.0, 0.0, 0.0, 0.0]
    else:
        a, b = crop.to_src([box[0], box[1]]), crop.to_src([box[2], box[3]])
        bbox = [round(a[0], 2), round(a[1], 2), round(b[0] - a[0], 2), round(b[1] - a[1], 2)]
    cf = {k: round(float(v), 4) if src_joints[k] is not None else 0.0 for k, v in conf.items()}
    return {"n": n, "joints": src_joints, "conf": cf, "bbox": bbox, "variant": variant,
            "detector": det_name, "headRule": rule}


def load_hints(path):
    """n -> YOLO plain person box [x,y,w,h] in source pixels (only boxes with area)."""
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return {r["n"]: r["bbox"] for r in json.load(f)
                if r["variant"] == "plain" and r["bbox"][2] > 1 and r["bbox"][3] > 1}


def hint_in_canvas(box, crop, canvas):
    """Source [x,y,w,h] -> crop canvas [x0,y0,x1,y1], clipped; None when missing or degenerate."""
    if box is None:
        return None
    a, b = crop.to_det([box[0], box[1]]), crop.to_det([box[0] + box[2], box[1] + box[3]])
    x0, y0 = max(0.0, a[0]), max(0.0, a[1])
    x1, y1 = min(float(canvas), b[0]), min(float(canvas), b[1])
    return [x0, y0, x1, y1] if x1 - x0 > 4 and y1 - y0 > 4 else None


def null_records(n, det_name):
    out = []
    for variant in ("plain", "flip"):
        j, c, rule, _ = null_result()
        out.append({"n": n, "joints": j, "conf": c, "bbox": [0.0, 0.0, 0.0, 0.0],
                    "variant": variant, "detector": det_name, "headRule": rule})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--detector", required=True, choices=["mediapipe", "yolo", "vitpose", "rtmpose"])
    p.add_argument("--id", required=True)
    p.add_argument("--crops", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--yolo-raw", default=None, help="YOLO raw json for person boxes (top-down detectors); "
                   "default dance-data/work/raw/yolo/<id>.json")
    p.add_argument("--ingest", default=common.default_ingest())
    p.add_argument("--no-flip", action="store_true", help="skip flip records (debug only; check-raw will fail)")
    args = p.parse_args(argv)

    if args.yolo_raw is None:
        args.yolo_raw = os.path.join(common.repo_root(), "dance-data", "work", "raw", "yolo", args.id + ".json")
    kept = [k[0] for k in common.kept_frames(args.ingest, args.id)]
    with open(args.crops) as f:
        crops = {r["n"]: r for r in json.load(f)}
    crop_dir = os.path.splitext(args.crops)[0]
    if set(crops) != set(kept):
        print("FAIL: crop frames %s differ from kept frames %s" % (sorted(crops), kept))
        return 1

    hints = load_hints(args.yolo_raw) if args.detector in ("vitpose", "rtmpose") else {}
    records = []
    try:
        det = {"mediapipe": MediaPipeDetector, "yolo": YoloDetector, "vitpose": VitPoseDetector,
               "rtmpose": RtmPoseDetector}[args.detector]()
    except Exception as e:  # record the failure, still emit a schema-valid all-null file
        print("DETECTOR INIT FAILED: %s: %s" % (type(e).__name__, e))
        det = None
    for n in kept:
        if det is None:
            records.extend(null_records(n, args.detector))
            continue
        r = crops[n]
        crop = common.Crop.from_dict(r)
        canvas = r["canvas"]
        img = cv2.imread(os.path.join(crop_dir, "frame-%06d.png" % n))
        if img is None:
            print("FAIL: cannot read crop PNG for n=%d" % n)
            return 1
        hint = hint_in_canvas(hints.get(n), crop, canvas)
        records.append(make_record(n, "plain", args.detector, det.detect(img, hint), crop, canvas))
        if not args.no_flip:
            flipped = np.ascontiguousarray(cv2.flip(img, 1))
            fhint = None if hint is None else [canvas - hint[2], hint[1], canvas - hint[0], hint[3]]
            records.append(make_record(n, "flip", args.detector, det.detect(flipped, fhint), crop, canvas))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(records, f)
    errs = common.validate_raw(records, kept)
    if errs:
        print("FAIL: %d schema error(s), first: %s" % (len(errs), errs[0]))
        return 1
    pl = common.plain_only(records)
    print("wrote %s frames=%d plain_coverage=%.3f" % (args.out, len(pl), common.coverage(pl)))
    return 0 if det is not None else 2


if __name__ == "__main__":
    sys.exit(main())
