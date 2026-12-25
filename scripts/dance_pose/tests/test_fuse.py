import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import common  # noqa: E402
import fuse  # noqa: E402

TORSO = 100.0


def base_pose(swing=0.0):
    """Figure facing the camera; dancer's l is on screen-right (lShoulder.x > rShoulder.x)."""
    j = {
        "head": [200, 60], "neck": [200, 100], "lShoulder": [230, 105], "rShoulder": [170, 105],
        "lElbow": [250, 150 + swing], "rElbow": [150, 150 - swing],
        "lWrist": [255, 200 + swing * 2], "rWrist": [145, 200 - swing * 2],
        "hipC": [200, 200], "lHip": [212, 200], "rHip": [188, 200],
        "lKnee": [215, 260], "rKnee": [185, 260],
        "lAnkle": [215, 320], "rAnkle": [185, 320],
    }
    common.derive_spine(j)
    return j


def frame_of(j, conf=0.9):
    fr = fuse.new_frame()
    for k, v in j.items():
        fr["j"][k] = list(v)
        fr["c"][k] = conf
    return fr


def sequence(n=30):
    return {i: frame_of(base_pose(15 * math.sin(i / 3.0))) for i in range(n)}


def test_swapped_chain_is_corrected():
    ser = sequence()
    truth = {n: fuse.copy_frame(f) for n, f in ser.items()}
    for n in range(10, 15):
        fuse.swap_chain(ser[n], fuse.CHAINS[0])  # arm chain exchanged
    log = []
    fuse.layer2(ser, [list(ser)], log, "t")
    for n in ser:
        for k in ("lShoulder", "lElbow", "lWrist", "rWrist"):
            assert fuse.dist(ser[n]["j"][k], truth[n]["j"][k]) < 1e-6, (n, k)
    assert [e["frame"] for e in log] == [10, 11, 12, 13, 14]


def test_segment_flip_by_facing_prior():
    ser = sequence(12)
    for f in ser.values():
        fuse.swap_all(f)
    log = []
    fuse.layer3(ser, [list(ser)], "morty-dancing", TORSO, log, "t")
    assert ser[0]["j"]["lShoulder"][0] > ser[0]["j"]["rShoulder"][0]
    assert log and log[0]["layer"] == 3 and log[0]["frame"] == 0


def test_jump_is_rejected_and_interpolated():
    ser = sequence(20)
    truth = ser[8]["j"]["lWrist"][:]
    ser[8]["j"]["lWrist"] = [truth[0] + 150, truth[1] - 120]  # 1.9 torso jump, neighbours still
    seg = [list(ser)]
    assert fuse.reject_outliers(ser, seg, TORSO) == 1
    assert ser[8]["j"]["lWrist"] is None
    assert fuse.fill_gaps(ser, seg) == 1
    assert fuse.dist(ser[8]["j"]["lWrist"], truth) < 8


def test_moving_neighbours_keep_big_move():
    ser = sequence(6)
    for n in range(3, 6):  # whole arm and shoulder travel together
        for k in ("lShoulder", "lElbow", "lWrist"):
            ser[n]["j"][k][0] += 80
    assert fuse.reject_outliers(ser, [list(ser)], TORSO) == 0


def test_long_gap_not_filled():
    ser = sequence(12)
    for n in range(4, 9):
        ser[n]["j"]["rAnkle"] = None
    assert fuse.fill_gaps(ser, [list(ser)]) == 0
    assert ser[6]["j"]["rAnkle"] is None


def test_smoothing_keeps_slow_oscillation():
    amp = 20.0
    # One-Euro (1 Hz cutoff, forward and backward) needs a slower wave than Savitzky-Golay.
    for method, win, per in (("savgol", 5, 24.0), ("savgol", 7, 24.0), ("oneeuro", 5, 90.0)):
        n = 180
        ser = {i: frame_of(base_pose()) for i in range(n)}
        for i in range(n):
            ser[i]["j"]["head"][1] = 60 + amp * math.sin(2 * math.pi * i / per)
        s = {i: fuse.copy_frame(f) for i, f in ser.items()}
        fuse.smooth(s, [list(s)], method, win, 15.0, TORSO)
        ys = [s[i]["j"]["head"][1] - 60 for i in range(6, n - 6)]
        got = (max(ys) - min(ys)) / 2
        assert abs(got - amp) / amp < 0.2, (method, win, got)


def test_savgol_reduces_noise():
    random.seed(1)
    ser = {i: frame_of(base_pose()) for i in range(60)}
    for i in ser:
        ser[i]["j"]["head"][0] += random.uniform(-4, 4)
    s = {i: fuse.copy_frame(f) for i, f in ser.items()}
    fuse.smooth(s, [list(s)], "savgol", 5, 15.0, TORSO)

    def var(d):
        return sum((d[i]["j"]["head"][0] - 200) ** 2 for i in d)
    assert var(s) < var(ser)


def test_segments_split_at_exempt_pairs():
    ns = list(range(18, 56))
    pairs = {(37, 38), (38, 39), (39, 40)}
    segs = fuse.make_segments(ns, pairs)
    assert [(s[0], s[-1]) for s in segs] == [(18, 37), (38, 38), (39, 39), (40, 55)]


def test_smoothing_does_not_straddle_exempt_frame():
    ser = {i: frame_of(base_pose()) for i in range(10)}
    for i in range(5, 10):
        ser[i]["j"]["head"][0] += 100  # step at the source jump
    segs = fuse.make_segments(list(range(10)), {(4, 5)})
    fuse.smooth(ser, segs, "savgol", 5, 15.0, TORSO)
    assert abs(ser[4]["j"]["head"][0] - 200) < 1e-6
    assert abs(ser[5]["j"]["head"][0] - 300) < 1e-6


def test_bone_fix_shortens_long_bone():
    ser = sequence(20)
    ser[7]["j"]["lWrist"] = [ser[7]["j"]["lElbow"][0] + 3, ser[7]["j"]["lElbow"][1] + 300]
    fuse.fix_bones(ser)
    med = fuse.bone_lengths({n: f for n, f in ser.items() if n != 7})["foreArm"]
    got = fuse.dist(ser[7]["j"]["lElbow"], ser[7]["j"]["lWrist"])
    assert got < 1.1 * med


def rec(n, variant, fr):
    return {"n": n, "variant": variant,
            "joints": {k: fr["j"][k] for k in fuse.JOINTS}, "conf": dict(fr["c"])}


def test_flip_merge_disagreement_halves_confidence():
    a, b = frame_of(base_pose(), 0.9), frame_of(base_pose(), 0.5)
    b["j"]["lWrist"][0] += 100
    m, _ = fuse.merge_flip(a, b, TORSO)
    assert m["j"]["lWrist"] == a["j"]["lWrist"]
    assert abs(m["c"]["lWrist"] - 0.45) < 1e-9
    assert abs(m["c"]["neck"] - 0.7) < 1e-9


def test_median_weighted_by_confidence():
    f1, f2, f3 = frame_of(base_pose(), 0.9), frame_of(base_pose(), 0.9), frame_of(base_pose(), 0.2)
    f3["j"]["head"] = [500, 500]
    m = fuse.median_frame([f1, f2, f3], TORSO)
    assert m["j"]["head"] == [200, 60]
    assert m["c"]["head"] < 0.9  # agreement fraction 2/3 lowers conf


def test_end_to_end_swapped_detector_and_jump():
    ns = list(range(24))
    truth = {n: frame_of(base_pose(15 * math.sin(n / 3.0))) for n in ns}
    raws = {}
    for d, bad in (("a", range(8, 14)), ("b", range(0)), ("c", range(0))):
        raw = {}
        for n in ns:
            fr = fuse.copy_frame(truth[n])
            if n in bad:
                fuse.swap_chain(fr, fuse.CHAINS[0])
            if d == "c" and n == 16:
                fr["j"]["rWrist"] = [fr["j"]["rWrist"][0] - 200, fr["j"]["rWrist"][1] - 200]
            raw[n] = {"plain": rec(n, "plain", fr), "flip": rec(n, "flip", fr)}
        raws[d] = raw
    for mode in ("ensemble", "single:a"):
        res = fuse.run_fusion("morty-dancing", raws, ns, TORSO, mode)
        for n in ns:
            for k in ("lWrist", "rWrist", "lElbow"):
                err = fuse.dist(res["base"][n]["j"][k], truth[n]["j"][k])
                assert err < 0.2 * TORSO, (mode, n, k, err)
    res = fuse.run_fusion("morty-dancing", raws, ns, TORSO, "ensemble")
    assert any(e["layer"] == 2 and e["source"] == "a" for e in res["swapLog"])
