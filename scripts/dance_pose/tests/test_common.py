import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402


def coco(**over):
    k = [[0, 0, 0.0] for _ in range(17)]
    pts = {0: (50, 10), 1: (48, 8), 2: (52, 8), 3: (45, 10), 4: (55, 10),
           5: (40, 30), 6: (60, 30), 7: (35, 45), 8: (65, 45), 9: (30, 60),
           10: (70, 60), 11: (45, 70), 12: (55, 70), 13: (44, 90), 14: (56, 90),
           15: (44, 110), 16: (56, 110)}
    for i, (x, y) in pts.items():
        k[i] = [x, y, 0.9]
    for name, v in over.items():
        k[int(name[1:])] = v
    return k


def test_coco_mapping():
    j, c, rule = common.map_coco17(coco())
    assert set(j) == set(common.JOINTS)
    assert j["neck"] == [50, 30] and j["hipC"] == [50, 70]
    assert j["lWrist"] == [30, 60] and j["rAnkle"] == [56, 110]
    assert rule == "eyes_ears_centroid" and j["head"] == [50, 9]


def test_head_falls_back_to_nose():
    j, c, rule = common.map_coco17(coco(k3=[0, 0, 0.0]))
    assert rule == "nose" and j["head"] == [50, 10]


def test_missing_joint_is_null():
    j, c, _ = common.map_coco17(coco(k9=[0, 0, 0.0]))
    assert j["lWrist"] is None and c["lWrist"] == 0.0


def test_mediapipe_mapping():
    k = [[0, 0, 0.0] for _ in range(33)]
    for i, p in {0: (50, 10), 11: (40, 30), 12: (60, 30), 23: (45, 70), 24: (55, 70),
                 27: (44, 110), 28: (56, 110)}.items():
        k[i] = [p[0], p[1], 1.0]
    j, c, rule = common.map_mediapipe33(k)
    assert rule == "nose" and j["head"] == [50, 10]
    assert j["neck"] == [50, 30] and j["hipC"] == [50, 70] and j["lAnkle"] == [44, 110]


def test_crop_roundtrip():
    cr = common.Crop(10, 20, 4.0)
    assert cr.to_src([40, 80]) == [20, 40]
    assert cr.to_src(cr.to_det([33.5, 77.25])) == [33.5, 77.25]
    assert cr.to_src(None) is None


def test_flip_unmap():
    j, c = common.unflip_joints({"lWrist": [10, 5], "rWrist": None, "head": [30, 1]},
                                {"lWrist": 0.8, "rWrist": 0.0, "head": 0.9}, 100)
    assert j["rWrist"] == [90, 5] and j["lWrist"] is None and j["head"] == [70, 1]
    assert c["rWrist"] == 0.8


def test_torso_length():
    poses = [{"neck": [0, 0], "hipC": [0, 10]}, {"neck": [0, 0], "hipC": [0, 30]},
             {"neck": None, "hipC": [0, 5]}, {"neck": [0, 0], "hipC": [0, 20]}]
    assert common.torso_length(poses) == 20


def make_frame(n, null=None):
    j = {k: [1.0, 2.0] for k in common.JOINTS}
    c = {k: 0.9 for k in common.JOINTS}
    if null:
        j[null], c[null] = None, 0.0
    return {"n": n, "joints": j, "conf": c, "bbox": [0, 0, 1, 1], "variant": "plain",
            "detector": "t", "headRule": "nose"}


def test_schema_good_and_coverage():
    fr = [make_frame(0), make_frame(1, null="lKnee")]
    assert common.validate_raw(fr, [0, 1]) == []
    assert common.coverage(fr) == 0.5


def test_schema_bad():
    assert common.validate_raw([make_frame(0)], [0, 1])  # count mismatch
    bad = make_frame(0)
    del bad["joints"]["head"]
    assert common.validate_raw([bad], [0])
    bad = make_frame(0)
    bad["variant"] = "x"
    assert common.validate_raw([bad], [0])
    bad = make_frame(0)
    bad["joints"]["head"] = None  # null but conf 0.9
    assert common.validate_raw([bad], [0])


def test_check_raw_cli(tmp_path):
    ing = {"g": {"frames": [{"n": 3, "delayMs": 50}, {"n": 4, "delayMs": 50}]}}
    (tmp_path / "ingest.json").write_text(json.dumps(ing))
    good = tmp_path / "good.json"
    good.write_text(json.dumps([make_frame(3), make_frame(4)]))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([make_frame(3)]))
    ip = str(tmp_path / "ingest.json")
    assert common.main(["check-raw", str(good), "--id", "g", "--ingest", ip]) == 0
    assert common.main(["check-raw", str(bad), "--id", "g", "--ingest", ip]) == 1


def test_crop_backmap_with_pad():
    cr = common.Crop(10, 20, 4.0, padX=30, padY=5)
    assert cr.to_det([12, 21]) == [38.0, 9.0]
    assert cr.to_src([38, 9]) == [12.0, 21.0]
    pt = [33.5, 77.25]
    assert cr.to_src(cr.to_det(pt)) == pt
    assert common.Crop.from_dict(cr.to_dict()).to_src([38, 9]) == [12.0, 21.0]
    assert common.Crop.from_dict({"x0": 1, "y0": 2, "scale": 2, "w": 9}).padX == 0
