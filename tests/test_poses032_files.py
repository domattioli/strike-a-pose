"""Files of slice 032: v5 generator config, P48v5 config and queue (spec 032 FR-001 to FR-004)."""

import csv
import dataclasses
import hashlib
import itertools
import json
import math
import re
import subprocess
from pathlib import Path

import pytest

from strike_a_pose.datagen.config import load_config as load_gen
from strike_a_pose.train.config import load_config

ROOT = Path(__file__).parents[1]
V4 = "configs/smpl_proc_v4/"
V5 = "configs/smpl_proc_v5/"
GEN4, GEN5 = V4 + "generate.yaml", V5 + "generate.yaml"
P48 = V4 + "ae_l128_direct_p48.yaml"
P48V5 = V5 + "ae_l128_direct_p48v5.yaml"
P48V5_RUN = "ae-l128-direct-p48v5-smpl_proc_v5"
Q_REC = "docs/results/030-long-run-v4/ae-l128-direct-p48-smpl_proc_v4-20261220T200253Z"
Q_PE = "docs/results/030-long-run-v4/pose-errors-p48-20261221T021553Z"
V4_RAW = "ef5f74b8ffea376b026cfebba467ecd0946eabb5e2d06792cd87566352d7c08d"
TRAIN_BASE = "5020624"
QUEUE = "docs/campaign-scripts/poses032_queue.sh"
PLAN = "specs/032-poses-v5/plan.md"


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


def _key_lines(path):
    lines = [ln for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]
    return [(ln.split(":", 1)[0], ln) for ln in lines if ln.strip()]


def _body(text: str, head: str, end: str = "\n}\n") -> str:
    start = text.index(head)
    return text[start : text.index(end, start)]


def _git_ok(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True).returncode == 0


def test_generate_v5_config():
    assert load_gen(GEN5) == dataclasses.replace(
        load_gen(GEN4), dataset_name="smpl_proc_v5", num_poses=27200
    )
    new, base = _key_lines(GEN5), _key_lines(GEN4)
    assert [k for k, _ in new] == [k for k, _ in base]
    base_lines = dict(base)
    for key, line in new:
        if key not in {"dataset_name", "num_poses"}:
            assert line == base_lines[key]
    nums = dict(new)["num_poses"]
    assert nums.startswith("num_poses: 27200")
    assert "spec 032" in nums


def test_p48v5_config():
    a = load_config(P48V5)
    base = load_config(P48)
    assert a == dataclasses.replace(
        base,
        run_name=P48V5_RUN,
        dataset_dir="data/generated/smpl_proc_v5",
        split_file="splits/smpl_proc_v5.json",
        epochs=15,
        train_images="disk",
    )
    assert base.train_images == "memory"
    assert base.seed == 0
    assert base.variational is False
    assert base.context_pca_k is None
    assert base.pose_weight == 10000.0
    assert base.select_weights == "final"
    assert base.early_stop is None
    assert base.lr_schedule == "cosine"
    assert base.score_train_pose is True
    assert base.pose_head_hidden == (256, 256)
    assert base.train_pose_fraction == 1.0


def test_p48v5_differs_only_in_named_lines():
    new, base = _key_lines(P48V5), _key_lines(P48)
    assert [k for k, _ in new] == [k for k, _ in base] + ["train_images"]
    base_lines = dict(base)
    for key, line in new:
        if key not in {"run_name", "dataset_dir", "split_file", "epochs", "train_images"}:
            assert line == base_lines[key]
    new_lines = dict(new)
    assert new_lines["epochs"].startswith("epochs: 15")
    assert "spec 032" in new_lines["epochs"]
    assert new_lines["train_images"].startswith("train_images: disk")


def test_p48v5_steps():
    with open("splits/smpl_proc_v4.json") as fh:
        s = json.load(fh)
    assert s["algorithm"] == "superset-v1"
    poses = s["poses"]
    union = set(poses["train"]) | set(poses["val"]) | set(poses["test"])
    assert union == set(range(14400))
    assert (len(poses["train"]), len(poses["val"]), len(poses["test"])) == (12800, 800, 800)
    n = 12800 + (27200 - 14400)
    assert n == 25600
    assert math.ceil(n * 8 / 64) * 15 == 48000 == math.ceil(12800 * 8 / 64) * 30


def test_reference_record():
    with open(Q_REC + "/metrics.json") as fh:
        m = json.load(fh)
    assert m["splits"]["test"]["pose_head"]["mpjpe_mm"] == 53.1495
    assert m["splits"]["val"]["pose_head"]["mpjpe_mm"] == 54.646
    assert m["train_fit"]["pose_head"]["mpjpe_mm"] == 38.511
    assert m["train_fit"]["samples"] == 102400
    assert m["training"]["steps"] == 48000
    assert m["training"]["epochs"] == 30
    assert m["selection"]["weights"] == "final"
    assert m["selection"]["epoch"] == 30
    assert m["dataset"]["manifest_sha256"] == V4_RAW
    sha = hashlib.sha256((ROOT / "splits/smpl_proc_v4.json").read_bytes()).hexdigest()
    assert m["dataset"]["split_file_sha256"] == sha
    with open(Q_REC + "/history.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 30
    assert rows[-1]["train_pose"] == "0.032865393"
    with open(Q_REC + "/run_info.json") as fh:
        info = json.load(fh)
    assert info["peak_rss_mb"] == 7593.2
    assert all(s["git"]["dirty"] is False for s in info["sessions"])
    with open(Q_PE + "/pose_errors.json") as fh:
        pe = json.load(fh)
    assert pe["splits"]["test"]["plain_mm"] == 53.1495
    assert pe["splits"]["test"]["recorded_mm"] == 53.1495
    assert pe["splits"]["test"]["a0_exact"] is True
    assert pe["splits"]["train"]["plain_mm"] == 38.511
    assert 53.1495 - 38.511 == pytest.approx(14.6385, abs=1e-9)


def test_run_name_prefixes_disjoint():
    names = [
        P48V5_RUN,
        "ae-l128-direct-p48-smpl_proc_v4",
        "ae-l128-direct-p24-smpl_proc_v4",
        "ae-l128-direct-p24disk-smpl_proc_v4",
        "ae-l128-direct-p24mem1-smpl_proc_v4",
        "ae-l128-direct-e30-smpl_proc_v3",
        "pose-errors-p24",
        "pose-errors-p24-on-v3",
        "pose-errors-p24-repro030",
        "pose-errors-p48",
        "pose-errors-p48-on-v3",
        "pose-errors-p48-repro032",
        "pose-errors-p48v5",
        "pose-errors-p48v5-on-v4",
    ]
    for a, b in itertools.permutations(names, 2):
        assert not b.startswith(a + "-2026")


def test_poses032_queue():
    q = ROOT / QUEUE
    assert subprocess.run(["sh", "-n", str(q)]).returncode == 0
    text = q.read_text()
    assert text.count('log "QUEUE_DONE"') == 1
    assert "QUEUE_DONE" in [ln for ln in text.splitlines() if ln.strip()][-1]
    for needle in (
        "data/smpl_queue.lock",
        "MEM_NEED_MB=9728",
        "DISK_NEED_MB=17408",
        "MemAvailable",
        "MEMORY_STOP",
        "QUEUE_INCOMPLETE",
        "STALE",
        "not counted as OOM",
        "runs/stale032",
        "resume_tried",
        "LAUNCH=",
        "/proc/sys/kernel/random/boot_id)-$$",
        "checkpoint.pt",
        "[s]trike-a-pose-train",
        "[s]trike-a-pose-eval",
        "[s]trike-a-pose-data",
        "data/headz022_anchor.ok",
        "assets/smpl/SMPL_NEUTRAL.npz",
        "Q_REC=" + Q_REC,
        "V4_RAW=" + V4_RAW,
        "TRAIN_BASE=" + TRAIN_BASE,
        "-- src/strike_a_pose/train uv.lock pyproject.toml",
        "git ls-files --error-unmatch $SP4",
        "gen $c4/generate.yaml $V4",
        "gen $c5/generate.yaml $V5",
        "--config $1 --seed 0",
        "--overwrite",
        '"complete": true',
        "extend-split $V5 --base-split $SP4 --out $SP5",
        "n==25600",
        "*15==48000",
        "check-superset --base-dir $V4 --base-split $SP4 --dir $V5 --split $SP5 --out $C0",
        "C0=data/superset032.json",
        "'\"common_test\": true'",
        "data/superset032.override",
        "PRR=pose-errors-p48-repro032",
        "errors $Q $PRR --splits test val",
        "53.1495",
        "54.646",
        "data/repro032.override",
        "R0 not checked",
        "errors $P $PEP --splits test val",
        "--dataset-dir $V4 --split-file $SP4 --splits test val train",
        "num_poses=27200",
        "epochs=15",
        'train_images="disk"',
        "10000.0",
        "score_train_pose",
    ):
        assert needle in text, needle
    for banned in (
        "stale029",
        "stale030",
        "stale031",
        "superset029",
        "superset030",
        "TRAIN_BASE=d16a744",
        "MEM_NEED_MB=10752",
        "--split-file $SP5",
        "strike-a-pose-eval sample",
        "strike-a-pose-eval baseline",
        "rm -rf",
        "--force",
        '[ "$(cat "$d/resume_tried")" = "$bid" ]',
    ):
        assert banned not in text, banned
    # pose-errors never runs on v5's own train split (spec 032 design decision 4)
    for ln in text.splitlines():
        assert not ("$PEP" in ln and "train" in ln), ln
    for var, expected, root in (
        ("c4", {"generate.yaml"}, V4),
        ("c5", {"generate.yaml", "ae_l128_direct_p48v5.yaml"}, V5),
    ):
        names = set(re.findall(r"\$" + var + r"/([A-Za-z0-9_.]+\.yaml)", text))
        assert names == expected
        for n in names:
            assert (ROOT / root / n).is_file()
    body_lines = text[text.index("pass=0") :].splitlines()

    def first(needle: str, exact: bool = False) -> int:
        for i, ln in enumerate(body_lines):
            if (ln == needle) if exact else (needle in ln):
                return i
        raise AssertionError(needle)

    pos = [
        first("gen $c4/generate.yaml $V4"),
        first("pin4", True),
        first("r0", True),
        first("gen $c5/generate.yaml $V5"),
        first("split5", True),
        first("pin5", True),
        first("c0", True),
        first("ae_l128_direct_p48v5.yaml"),
        first("errors $P $PEP"),
        first("errors $P $PEX"),
    ]
    assert pos == sorted(set(pos))
    fn = _body(text, "train() {")
    assert fn.index("runs/stale032") < fn.index('memcheck "$2"') < fn.index("resume_tried")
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
        < fn.index("superset032.override")
        < fn.rindex("exit 1")  # the stop after the override test, not the failed-check exit
    )
    fn = _body(text, "r0() {")
    assert (
        fn.index("checkpoint.pt")
        < fn.index("V4_RAW")
        < fn.index("errors $Q $PRR")
        < fn.index("53.1495")
        < fn.index("repro032.override")
        < fn.rindex("exit 1")
    )
    fn = _body(text, "gen() {")
    assert fn.index('"complete": true') < fn.index("memcheck") < fn.index("--overwrite")
    fn = _body(text, "split5() {")
    assert fn.index("memcheck") < fn.index("extend-split")


def test_queue_matches_plan():
    """The queue is the plan's queue text with the Markdown indent (4 spaces) removed."""
    plan = (ROOT / PLAN).read_text().splitlines()
    start = plan.index("    #!/bin/sh")
    end = plan.index('    log "QUEUE_DONE"')
    text = "\n".join(ln[4:] for ln in plan[start : end + 1]) + "\n"
    assert (ROOT / QUEUE).read_text() == text


def test_no_code_change_032():
    # spec 032 FR-003: nothing under src/, no lock change, v4's split untouched; v5's split is new
    if not _git_ok("cat-file", "-e", "edccea5"):
        pytest.skip("edccea5 not available")
    assert _git_ok(
        "diff",
        "--quiet",
        "edccea5",
        "--",
        "src/",
        "uv.lock",
        "pyproject.toml",
        "splits/",
        ":(exclude)splits/smpl_proc_v5.json",
    )
    if not _git_ok("cat-file", "-e", TRAIN_BASE):
        pytest.skip(f"{TRAIN_BASE} not available")
    assert _git_ok(
        "diff", "--quiet", TRAIN_BASE, "--", "src/strike_a_pose/train", "uv.lock", "pyproject.toml"
    )
