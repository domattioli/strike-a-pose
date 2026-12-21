"""Files of slice 030: P48 config and queue (spec 030 FR-001, FR-002, FR-003)."""

import dataclasses
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import pytest

from strike_a_pose.train.config import load_config

ROOT = Path(__file__).parents[1]
V4 = "configs/smpl_proc_v4/"
P24 = V4 + "ae_l128_direct_p24.yaml"
P48 = V4 + "ae_l128_direct_p48.yaml"
P48_RUN = "ae-l128-direct-p48-smpl_proc_v4"
Q_REC = "docs/results/029-more-poses/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z"
Q_PE = "docs/results/029-more-poses/pose-errors-p24-20261220T191317Z"
V4_RAW = "ef5f74b8ffea376b026cfebba467ecd0946eabb5e2d06792cd87566352d7c08d"
QUEUE = "docs/campaign-scripts/longrun030_queue.sh"
PLAN = "specs/030-long-run-v4/plan.md"


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


def _key_lines(path):
    lines = [ln for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]
    return [(ln.split(":", 1)[0], ln) for ln in lines if ln.strip()]


def _body(text: str, head: str, end: str = "\n}\n") -> str:
    start = text.index(head)
    return text[start : text.index(end, start)]


def test_p48_config():
    a = load_config(P48)
    assert a == dataclasses.replace(load_config(P24), run_name=P48_RUN, epochs=30)
    assert a.seed == 0
    assert a.variational is False
    assert a.pose_weight == 10000.0
    assert a.select_weights == "final"
    assert a.early_stop is None
    assert a.lr_schedule == "cosine"
    assert a.score_train_pose is True
    assert a.pose_head_hidden == (256, 256)
    assert a.train_pose_fraction == 1.0
    assert a.dataset_dir == "data/generated/smpl_proc_v4"
    assert a.split_file == "splits/smpl_proc_v4.json"


def test_p48_differs_only_in_named_lines():
    new, base = _key_lines(P48), _key_lines(P24)
    assert [k for k, _ in new] == [k for k, _ in base]
    base_lines = dict(base)
    for key, line in new:
        if key not in {"run_name", "epochs"}:
            assert line == base_lines[key]
    epochs = dict(new)["epochs"]
    assert epochs.startswith("epochs: 30")
    assert "spec 030" in epochs


def test_p48_steps():
    with open("splits/smpl_proc_v4.json") as fh:
        s = json.load(fh)
    assert s["algorithm"] == "superset-v1"
    assert s["counts"]["train"]["poses"] == 12800
    assert s["counts"]["train"]["samples"] == 102400
    assert s["counts"]["val"]["poses"] == 800
    assert s["counts"]["test"]["poses"] == 800
    assert math.ceil(102400 / 64) * 30 == 48000 == 2 * math.ceil(102400 / 64) * 15


def test_reference_record():
    with open(Q_REC + "/metrics.json") as fh:
        m = json.load(fh)
    assert m["splits"]["test"]["pose_head"]["mpjpe_mm"] == 58.1753
    assert m["splits"]["val"]["pose_head"]["mpjpe_mm"] == 59.9739
    assert m["train_fit"]["pose_head"]["mpjpe_mm"] == 48.9917
    assert m["train_fit"]["samples"] == 102400
    assert m["training"]["steps"] == 24000
    assert m["training"]["epochs"] == 15
    assert m["selection"]["weights"] == "final"
    assert m["selection"]["epoch"] == 15
    assert m["dataset"]["manifest_sha256"] == V4_RAW
    sha = hashlib.sha256((ROOT / "splits/smpl_proc_v4.json").read_bytes()).hexdigest()
    assert m["dataset"]["split_file_sha256"] == sha
    with open(Q_REC + "/run_info.json") as fh:
        info = json.load(fh)
    assert info["peak_rss_mb"] == 7436.6
    assert all(s["git"]["dirty"] is False for s in info["sessions"])
    with open(Q_PE + "/pose_errors.json") as fh:
        pe = json.load(fh)
    assert pe["splits"]["test"]["plain_mm"] == 58.1753
    assert pe["splits"]["test"]["recorded_mm"] == 58.1753
    assert pe["splits"]["test"]["a0_exact"] is True
    assert pe["splits"]["train"]["plain_mm"] == 48.9917
    assert 58.1753 - 48.9917 == pytest.approx(9.1836, abs=1e-9)


def test_run_name_prefixes_disjoint():
    names = [
        P48_RUN,
        "ae-l128-direct-p24-smpl_proc_v4",
        "ae-l128-direct-e30-smpl_proc_v3",
        "ae-l128-direct-ref026-smpl_proc_v3",
        "pose-errors-p24",
        "pose-errors-p24-on-v3",
        "pose-errors-p24-repro030",
        "pose-errors-p48",
        "pose-errors-p48-on-v3",
        "pose-errors-e30",
        "pose-errors-e30-on-v4",
    ]
    for a in names:
        for b in names:
            if a != b:
                assert not b.startswith(a + "-2026")


def test_longrun030_queue():
    q = ROOT / QUEUE
    assert subprocess.run(["sh", "-n", str(q)]).returncode == 0
    text = q.read_text()
    assert text.count('log "QUEUE_DONE"') == 1
    assert "QUEUE_DONE" in [ln for ln in text.splitlines() if ln.strip()][-1]
    for needle in (
        "data/smpl_queue.lock",
        "CONTENT_SHA=d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7",
        "V4_RAW=" + V4_RAW,
        "Q_REC=" + Q_REC,
        "TRAIN_BASE=d16a744",
        "-- src/strike_a_pose/train uv.lock pyproject.toml",
        "data/headz022_anchor.ok",
        "MemAvailable",
        "MEM_NEED_MB=9728",
        "DISK_NEED_MB=",
        "MEMORY_STOP",
        "QUEUE_INCOMPLETE",
        "STALE",
        "not counted as OOM",
        "assets/smpl/SMPL_NEUTRAL.npz",
        "resume_tried",
        "LAUNCH=",
        "/proc/sys/kernel/random/boot_id)-$$",
        "checkpoint.pt",
        "runs/stale030",
        "[s]trike-a-pose-train",
        "[s]trike-a-pose-eval",
        "[s]trike-a-pose-data",
        "--config $c4/generate.yaml --seed 0",
        "--overwrite",
        '"complete": true',
        "n==12800",
        "*30==48000",
        "check-superset --base-dir $V3 --base-split $SP3 --dir $V4 --split $SP4 --out $C0",
        "C0=data/superset030.json",
        "'\"common_test\": true'",
        "data/superset030.override",
        "PRR=pose-errors-p24-repro030",
        "errors $Q $PRR --splits test val",
        "58.1753",
        "59.9739",
        "data/repro030.override",
        "R0 not checked",
        "--dataset-dir $V3 --split-file $SP3 --splits test val train",
        "git ls-files --error-unmatch $SP4",
        "epochs=30",
        "10000.0",
        "score_train_pose",
    ):
        assert needle in text, needle
    for banned in (
        "stale029",
        "superset029",
        "MEM_NEED_MB=10752",
        "extend-split $V4",
        "strike-a-pose-eval sample",
        "strike-a-pose-eval baseline",
        "rm -rf",
        "--force",
        '[ "$(cat "$d/resume_tried")" = "$bid" ]',
    ):
        assert banned not in text, banned
    names = set(re.findall(r"\$c4/([A-Za-z0-9_.]+\.yaml)", text))
    assert names == {"generate.yaml", "ae_l128_direct_p48.yaml"}
    for n in names:
        assert (ROOT / V4 / n).is_file()
    body_lines = text[text.index("pass=0") :].splitlines()

    def first(needle: str, exact: bool = False) -> int:
        for i, ln in enumerate(body_lines):
            if (ln == needle) if exact else (needle in ln):
                return i
        raise AssertionError(needle)

    pos = [
        first("gen", True),
        first("pin4", True),
        first("c0", True),
        first("r0", True),
        first("ae_l128_direct_p48.yaml"),
        first("errors $P $PEP"),
        first("errors $P $PEX"),
    ]
    assert pos == sorted(set(pos))
    fn = _body(text, "train() {")
    assert fn.index("runs/stale030") < fn.index('memcheck "$2"') < fn.index("resume_tried")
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
        < fn.index("superset030.override")
        < fn.rindex("exit 1")  # the stop after the override test, not the failed-check exit
    )
    fn = _body(text, "r0() {")
    assert (
        fn.index("checkpoint.pt")
        < fn.index("V4_RAW")
        < fn.index("errors $Q $PRR")
        < fn.index("58.1753")
        < fn.index("repro030.override")
        < fn.rindex("exit 1")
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


def _git_ok(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True).returncode == 0


def test_no_code_change_030():
    if not _git_ok("cat-file", "-e", "61946c8"):
        pytest.skip("61946c8 not available")
    assert _git_ok(
        "diff",
        "--quiet",
        "61946c8",
        "--",
        "src/",
        ":(exclude)src/strike_a_pose/train",  # spec 031: the train package may change
        "uv.lock",
        "pyproject.toml",
        "splits/",
        ":(exclude)splits/smpl_proc_v5.json",  # spec 032: v5's superset split is added
    )
    if not _git_ok("cat-file", "-e", "d16a744"):
        pytest.skip("d16a744 not available")
    assert _git_ok(
        "diff",
        "--quiet",
        "d16a744",
        "--",
        "src/strike_a_pose/train/__init__.py",  # spec 031: config.py, trainer.py, disk_images.py
        "src/strike_a_pose/train/cli.py",  # may change
        "src/strike_a_pose/train/guards.py",
        "src/strike_a_pose/train/objective.py",
        "uv.lock",
        "pyproject.toml",
    )
