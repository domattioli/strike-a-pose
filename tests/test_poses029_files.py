"""Files of slice 029: v4 generator config, P24 config and queue (spec 029 FR-005, FR-006)."""

import dataclasses
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import pytest

from strike_a_pose.datagen.config import load_config as load_gen
from strike_a_pose.train.config import load_config

ROOT = Path(__file__).parents[1]
V3 = "configs/smpl_proc_v3/"
V4 = "configs/smpl_proc_v4/"
GEN3, GEN4 = V3 + "generate.yaml", V4 + "generate.yaml"
S30 = V3 + "ae_l128_direct_e30.yaml"
P24 = V4 + "ae_l128_direct_p24.yaml"
P24_RUN = "ae-l128-direct-p24-smpl_proc_v4"
S_REC = "docs/results/028-schedule-ambiguity/ae-l128-direct-e30-smpl_proc_v3-20261220T112428Z"
S_PE = "docs/results/028-schedule-ambiguity/pose-errors-e30-20261220T144400Z"
SHA = "d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7"
QUEUE = "docs/campaign-scripts/poses029_queue.sh"
PLAN = "specs/029-more-poses/plan.md"


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


def _key_lines(path):
    lines = [ln for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]
    return [(ln.split(":", 1)[0], ln) for ln in lines if ln.strip()]


def test_generate_v4_config():
    assert load_gen(GEN4) == dataclasses.replace(
        load_gen(GEN3), dataset_name="smpl_proc_v4", num_poses=14400
    )
    new, base = _key_lines(GEN4), _key_lines(GEN3)
    assert [k for k, _ in new] == [k for k, _ in base]
    base_lines = dict(base)
    for key, line in new:
        if key not in {"dataset_name", "num_poses"}:
            assert line == base_lines[key]
    nums = dict(new)["num_poses"]
    assert nums.startswith("num_poses: 14400")
    assert "spec 029" in nums


def test_p24_config():
    a = load_config(P24)
    assert a == dataclasses.replace(
        load_config(S30),
        run_name=P24_RUN,
        dataset_dir="data/generated/smpl_proc_v4",
        split_file="splits/smpl_proc_v4.json",
        epochs=15,
    )
    assert a.seed == 0
    assert a.variational is False
    assert a.pose_weight == 10000.0
    assert a.select_weights == "final"
    assert a.early_stop is None
    assert a.lr_schedule == "cosine"
    assert a.score_train_pose is True
    assert a.pose_head_hidden == (256, 256)
    assert a.train_pose_fraction == 1.0


def test_p24_differs_only_in_named_lines():
    new, base = _key_lines(P24), _key_lines(S30)
    assert [k for k, _ in new] == [k for k, _ in base]
    base_lines = dict(base)
    for key, line in new:
        if key not in {"run_name", "dataset_dir", "split_file", "epochs"}:
            assert line == base_lines[key]
    epochs = dict(new)["epochs"]
    assert epochs.startswith("epochs: 15")
    assert "spec 029" in epochs


def test_p24_steps():
    with open("splits/smpl_proc_v3.json") as fh:
        s = json.load(fh)
    poses = s["poses"]
    union = set(poses["train"]) | set(poses["val"]) | set(poses["test"])
    assert union == set(range(8000))
    assert (len(poses["train"]), len(poses["val"]), len(poses["test"])) == (6400, 800, 800)
    n = 6400 + (14400 - 8000)
    assert n == 12800
    assert math.ceil(n * 8 / 64) * 15 == 24000 == math.ceil(6400 * 8 / 64) * 30


def test_reference_record():
    with open(S_REC + "/metrics.json") as fh:
        m = json.load(fh)
    assert m["splits"]["test"]["pose_head"]["mpjpe_mm"] == 65.6568
    assert m["splits"]["val"]["pose_head"]["mpjpe_mm"] == 67.8919
    assert m["train_fit"]["pose_head"]["mpjpe_mm"] == 43.8194
    assert m["train_fit"]["samples"] == 51200
    assert m["training"]["steps"] == 24000
    assert m["selection"]["weights"] == "final"
    assert m["selection"]["epoch"] == 30
    sha = hashlib.sha256((ROOT / "splits/smpl_proc_v3.json").read_bytes()).hexdigest()
    assert m["dataset"]["split_file_sha256"] == sha
    with open(S_REC + "/run_info.json") as fh:
        info = json.load(fh)
    assert info["git"]["commit"] == "8dc891e34e6cdd0ffd2fa8a09dc482502e0a5ad1"
    assert info["git"]["dirty"] is False
    with open(S_PE + "/pose_errors.json") as fh:
        pe = json.load(fh)
    assert pe["splits"]["test"]["plain_mm"] == 65.6568
    assert pe["splits"]["test"]["recorded_mm"] == 65.6568
    assert pe["splits"]["test"]["a0_exact"] is True
    assert pe["splits"]["train"]["plain_mm"] == 43.8194
    assert 65.6568 - 43.8194 == pytest.approx(21.8374, abs=1e-9)


def test_run_name_prefixes_disjoint():
    names = [
        P24_RUN,
        "ae-l128-direct-e30-smpl_proc_v3",
        "ae-l128-direct-ref026-smpl_proc_v3",
        "ae-l128-direct-poses50-smpl_proc_v3",
        "ae-l128-direct-poses25-smpl_proc_v3",
        "ae-l128-direct-head1024x3-smpl_proc_v3",
        *(f"ae-l128-direct-e10-seed{s}-smpl_proc_v3" for s in (0, 1, 2)),
        "pose-errors-ref026",
        "pose-errors-e30",
        "pose-errors-e30-on-v4",
        "pose-errors-e30-regress029",  # lead ruling 9 regression check
        "pose-errors-p24",
        "pose-errors-p24-on-v3",
    ]
    for a in names:
        for b in names:
            if a != b:
                assert not b.startswith(a + "-2026")


def _body(text: str, head: str, end: str = "\n}\n") -> str:
    start = text.index(head)
    return text[start : text.index(end, start)]


def test_poses029_queue():
    q = ROOT / QUEUE
    assert subprocess.run(["sh", "-n", str(q)]).returncode == 0
    text = q.read_text()
    assert text.count('log "QUEUE_DONE"') == 1
    assert "QUEUE_DONE" in [ln for ln in text.splitlines() if ln.strip()][-1]
    for needle in (
        "data/smpl_queue.lock",
        SHA,
        "data/headz022_anchor.ok",
        "S_REC=" + S_REC,
        "TRAIN_BASE=d16a744",
        "-- src/strike_a_pose/train uv.lock pyproject.toml",
        "MemAvailable",
        "MEM_NEED_MB=10752",
        "DISK_NEED_MB=",
        "MEMORY_STOP",
        "QUEUE_INCOMPLETE",
        "assets/smpl/SMPL_NEUTRAL.npz",
        "resume_tried",
        "checkpoint.pt",
        "runs/stale029",
        "STALE",
        "not counted as OOM",
        "[s]trike-a-pose-train",
        "[s]trike-a-pose-eval",
        "[s]trike-a-pose-data",
        "--config $c4/generate.yaml --seed 0",
        "--overwrite",
        '"complete": true',
        "extend-split $V4 --base-split $SP3 --out $SP4",
        "check-superset --base-dir $V3 --base-split $SP3 --dir $V4 --split $SP4 --out $C0",
        "'\"common_test\": true'",
        "data/superset029.override",
        "superset-v1",
        "n==12800",
        "--dataset-dir $V4 --split-file $SP4 --splits test val",
        "--dataset-dir $V3 --split-file $SP3 --splits test val train",
        "pose_errors.json",
        "--dataset-dir",
        "num_poses=14400",
        "epochs=15",
        "10000.0",
        "score_train_pose",
        # lead ruling 9: S30 on v3 again through the changed pose-errors
        "PER=pose-errors-e30-regress029",
        "errors $S $PER\n",
        "done_pe $S $PER",
    ):
        assert needle in text, needle
    for banned in (
        "stale026",
        "stale028",
        "MEM_NEED_MB=8192",
        "strike-a-pose-eval sample",
        "strike-a-pose-eval baseline",
        "c5d962c",
        "rm -rf",
        "--force",
    ):
        assert banned not in text, banned
    names = set(re.findall(r"\$c4/([A-Za-z0-9_.]+\.yaml)", text))
    assert names == {"generate.yaml", "ae_l128_direct_p24.yaml"}
    for n in names:
        assert (ROOT / V4 / n).is_file()
    assert "$c/" not in text
    body_lines = text[text.index("pass=0") :].splitlines()

    def first(needle: str, exact: bool = False) -> int:
        for i, ln in enumerate(body_lines):
            if (ln == needle) if exact else (needle in ln):
                return i
        raise AssertionError(needle)

    pos = [
        first("gen", True),
        first("split4", True),
        first("pin4", True),
        first("c0", True),
        first("errors $S $PES"),
        first("errors $S $PER"),
        first("ae_l128_direct_p24.yaml"),
        first("errors $P $PEP"),
        first("errors $P $PEX"),
    ]
    assert pos == sorted(set(pos))
    fn = _body(text, "train() {")
    assert fn.index("runs/stale029") < fn.index('memcheck "$2"') < fn.index("resume_tried")
    fn = _body(text, "errors() {")
    assert (
        fn.index("pose_errors.json")
        < fn.index('memcheck "$r"')
        < fn.index("strike-a-pose-eval pose-errors")
    )
    fn = _body(text, "c0() {")
    assert (
        fn.index("memcheck")
        < fn.index("check-superset")
        < fn.index("'\"common_test\": true'")
        < fn.index("superset029.override")
        < fn.rindex("exit 1")  # the stop after the override test, not the failed-check exit
    )
    fn = _body(text, "gen() {")
    assert fn.index('"complete": true') < fn.index("memcheck") < fn.index("--overwrite")


def test_queue_matches_plan():
    """The queue is the plan's queue text with the Markdown indent (4 spaces) removed."""
    plan = (ROOT / PLAN).read_text().splitlines()
    start = plan.index("    #!/bin/sh")
    end = plan.index('    log "QUEUE_DONE"')
    text = "\n".join(ln[4:] for ln in plan[start : end + 1]) + "\n"
    assert (ROOT / QUEUE).read_text() == text
