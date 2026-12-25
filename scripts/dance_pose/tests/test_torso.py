"""Spine chain (neck, spineU, spineL, hipC) and hip joints (lHip, rHip): 17-joint schema."""
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import common  # noqa: E402
import fuse  # noqa: E402
import score  # noqa: E402

IDS = ["lawyer-morty", "dancing", "morty-dancing", "happy-dance"]
POSES = os.path.join(common.repo_root(), "dance-data", "poses")
NEW = ["spineU", "spineL", "lHip", "rHip"]


def test_schema_has_17_joints_and_hip_pair():
    assert len(common.JOINTS) == 17 == common.N_JOINTS
    assert ("lHip", "rHip") in common.LR_PAIRS
    assert common.swap_lr({"lHip": 1, "rHip": 2}) == {"rHip": 1, "lHip": 2}


def test_mapping_hips_from_coco_11_12_and_mediapipe_23_24():
    assert common.COCO17["lHip"] == [11] and common.COCO17["rHip"] == [12]
    assert common.MEDIAPIPE33["lHip"] == [23] and common.MEDIAPIPE33["rHip"] == [24]


def test_spine_interpolation_and_confidence_rule():
    kp = [[0, 0, 0.0] for _ in range(17)]
    kp[5], kp[6] = [40, 30, 0.9], [60, 30, 0.7]
    kp[11], kp[12] = [45, 90, 0.5], [55, 90, 0.8]
    j, c, _ = common.map_coco17(kp)
    assert j["neck"] == [50, 30] and j["hipC"] == [50, 90]
    assert j["spineU"] == pytest.approx([50, 50]) and j["spineL"] == pytest.approx([50, 70])
    assert c["spineU"] == c["spineL"] == min(c["neck"], c["hipC"]) == 0.5
    assert j["lHip"] == [45, 90] and j["rHip"] == [55, 90]


def test_spine_none_when_neck_missing():
    j = {"neck": None, "hipC": [0, 10]}
    c = {"neck": 0.0, "hipC": 0.9}
    common.derive_spine(j, c)
    assert j["spineU"] is None and c["spineL"] == 0.0


def test_recenter_hips_keeps_vector_and_never_invents():
    j = {"lHip": [10, 0], "rHip": [-6, 2], "hipC": [1, 1]}
    common.recenter_hips(j)
    assert [(j["lHip"][i] + j["rHip"][i]) / 2 for i in (0, 1)] == pytest.approx([1, 1])
    assert j["lHip"][0] - j["rHip"][0] == pytest.approx(16)
    k = {"lHip": None, "rHip": [-6, 2], "hipC": [1, 1]}
    common.recenter_hips(k)
    assert k["lHip"] is None and k["rHip"] == [-6, 2]


def test_fuse_swaps_hips_with_the_leg_chain():
    fr = fuse.new_frame()
    fr["j"]["lHip"], fr["j"]["rHip"] = [10, 0], [-10, 0]
    fr["j"]["lKnee"], fr["j"]["rKnee"] = [10, 50], [-10, 50]
    fuse.swap_chain(fr, fuse.CHAINS[1])
    assert fr["j"]["lHip"] == [-10, 0] and fr["j"]["rKnee"] == [10, 50]


def test_fuse_bone_fix_keeps_hip_midpoint_on_hipc():
    fr = {}
    for i in range(10):
        j = {k: None for k in common.JOINTS}
        j.update({"lHip": [212, 200], "rHip": [188, 200], "hipC": [200 + i, 200],
                  "lKnee": [212, 260], "rKnee": [188, 260], "neck": [200, 100]})
        fr[i] = {"j": j, "c": {k: 0.9 for k in common.JOINTS}}
    fuse.fix_bones(fr)
    for f in fr.values():
        j = f["j"]
        mid = [(j["lHip"][0] + j["rHip"][0]) / 2, (j["lHip"][1] + j["rHip"][1]) / 2]
        assert mid == pytest.approx(j["hipC"])


def _pose(spineU, spineL):
    return {"neck": [0, 0], "hipC": [0, 100], "spineU": spineU, "spineL": spineL,
            "lHip": [10, 100], "rHip": [-10, 100]}


def test_score_spine_checks():
    assert score.spine_issues(0, _pose([0, 33], [0, 67]), 100.0) == []
    kinds = {e["kind"] for e in score.spine_issues(0, _pose([0, 67], [0, 33]), 100.0)}
    assert "spine_order" in kinds
    kinds = {e["kind"] for e in score.spine_issues(0, _pose([30, 33], [0, 67]), 100.0)}
    assert "spine_off_line" in kinds
    bad = _pose([0, 33], [0, 67])
    bad["lHip"] = [40, 100]
    assert {e["kind"] for e in score.spine_issues(0, bad, 100.0)} == {"hip_mid_off_hipC"}


def test_torso_length_stays_neck_to_hipc():
    p = [{"neck": [0, 0], "hipC": [0, 100], "spineU": [5, 33], "lHip": [30, 90]}]
    assert common.torso_length(p) == 100


@pytest.mark.parametrize("gid", IDS)
def test_deliverable_has_new_joints_in_every_frame(gid):
    with open(os.path.join(POSES, gid + ".json")) as f:
        poses = json.load(f)
    assert poses
    for n, fr in poses.items():
        for k in common.JOINTS:
            assert score._ok(fr.get(k)), (gid, n, k)
        for k in NEW:
            assert k in fr


@pytest.mark.parametrize("gid", IDS)
def test_deliverable_spine_ordered_along_neck_hipc_and_hips_centred(gid):
    with open(os.path.join(POSES, gid + ".json")) as f:
        poses = json.load(f)
    ps = {int(n): {k: v for k, v in fr.items() if not k.startswith("_")} for n, fr in poses.items()}
    torso = common.torso_length(list(ps.values()))
    for n, fr in ps.items():
        a, b = fr["neck"], fr["hipC"]
        vx, vy = b[0] - a[0], b[1] - a[1]
        L2 = vx * vx + vy * vy
        ts = [0.0]
        for name in ("spineU", "spineL"):
            p = fr[name]
            ts.append(((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / L2)
            off = abs((p[0] - a[0]) * vy - (p[1] - a[1]) * vx) / math.sqrt(L2) / torso
            assert off <= 0.15, (gid, n, name, off)
        ts.append(1.0)
        assert all(x < y for x, y in zip(ts, ts[1:])), (gid, n, ts)
        mid = [(fr["lHip"][i] + fr["rHip"][i]) / 2 for i in (0, 1)]
        assert math.hypot(mid[0] - b[0], mid[1] - b[1]) / torso <= 0.05, (gid, n)
