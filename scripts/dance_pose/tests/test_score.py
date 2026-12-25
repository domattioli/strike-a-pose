import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import common  # noqa: E402
import score  # noqa: E402

TORSO = 100.0
SWAP = {"lShoulder": "rShoulder", "lElbow": "rElbow", "lWrist": "rWrist",
        "lHip": "rHip", "lKnee": "rKnee", "lAnkle": "rAnkle"}
SWAP.update({v: k for k, v in list(SWAP.items())})


def frame(t):
    """Standing dancer facing camera (lX.x > rX.x), gentle bob and sway."""
    bob = 6 * math.sin(t * 0.8)
    sway = 5 * math.sin(t * 0.8)
    hx, hy = 200 + sway, 300 + bob
    neck = [hx, hy - TORSO]
    fr = {
        "head": [hx, hy - TORSO - 40], "neck": neck,
        "lShoulder": [hx + 25, hy - TORSO + 5], "rShoulder": [hx - 25, hy - TORSO + 5],
        "lElbow": [hx + 30, hy - 50], "rElbow": [hx - 30, hy - 50],
        "lWrist": [hx + 30, hy], "rWrist": [hx - 30, hy],
        "hipC": [hx, hy], "lHip": [hx + 12, hy], "rHip": [hx - 12, hy],
        "lKnee": [hx + 12, hy + 60], "rKnee": [hx - 12, hy + 60],
        "lAnkle": [hx + 12, hy + 120], "rAnkle": [hx - 12, hy + 120],
    }
    common.derive_spine(fr)
    return fr


def seq(n=16):
    return {i: frame(i) for i in range(n)}


RUBRIC = {"predicates": [
    {"name": "standing", "range": None, "check": "knee_bend", "params": {"min": 150},
     "tolerance": 0.0, "weight": 1},
    {"name": "arms hang", "range": None, "check": "angle",
     "params": {"from": "lShoulder", "to": "lWrist", "center": 180, "half_width": 20},
     "tolerance": 0.0, "weight": 1},
]}


def run(poses):
    inferred = {n: set() for n in poses}
    return score.score_poses("syn", poses, inferred, RUBRIC, expected_ns=sorted(poses))


def test_clean_sequence_passes():
    rep = run(seq())
    assert rep["passed"], rep
    assert rep["score"] == 1.0
    assert rep["jump_count"] == 0
    assert rep["crossings"] == []
    assert rep["bone"] == [] and rep["torso_issues"] == [] and rep["completeness"] == []
    assert rep["jitter"] is not None


def test_swapped_frame_and_jump_give_exactly_those_failures():
    poses = seq()
    poses[5] = {SWAP.get(k, k): v for k, v in poses[5].items()}  # swapped l/r names
    poses[11]["lWrist"] = [poses[11]["lWrist"][0] + 40, poses[11]["lWrist"][1]]  # 0.4 torso
    rep = run(poses)
    assert not rep["passed"]
    cross_n = {c["n"] for c in rep["crossings"]}
    assert cross_n == {5, 6}  # swap in, swap out
    assert {c["pair"] for c in rep["crossings"]} == {"shoulder", "wrist", "ankle"}
    jump_frames = {j["n"] for j in rep["jumps"]}
    assert jump_frames == {5, 6, 11, 12}
    only_wrist = [j for j in rep["jumps"] if j["n"] in (11, 12)]
    assert {j["joint"] for j in only_wrist} == {"lWrist"}
    assert rep["worst"]["disp_torso"] >= 0.4 - 1e-6


def test_exempt_pair_skips_jump():
    poses = seq()
    poses[8]["lWrist"] = [poses[8]["lWrist"][0] + 40, poses[8]["lWrist"][1]]
    ns = sorted(poses)
    ex = score.exempt_pairs(ns, [8], set())
    jumps, _w, hits = score.check_jumps(ns, poses, TORSO, ex)
    assert jumps == [] and hits == 2


def test_inferred_joint_exempt_from_completeness():
    poses = seq()
    poses[3]["lKnee"] = None
    inferred = {n: set() for n in poses}
    assert score.check_completeness(poses, inferred, sorted(poses))
    inferred[3] = {"lKnee"}
    assert score.check_completeness(poses, inferred, sorted(poses)) == []


def test_facing_change_is_not_a_crossing():
    poses = seq(16)
    for n in range(8, 16):  # held mirror: whole body turns around
        poses[n] = {SWAP.get(k, k): v for k, v in poses[n].items()}
    ns = sorted(poses)
    crossings, facing, _ = score.check_crossings(ns, poses, TORSO)
    assert crossings == [] and facing == [8]
