"""Files of slice 028: S30 config and queue (spec 028 FR-004, FR-005)."""

import dataclasses
import json
import math
import re
import subprocess
from pathlib import Path

import pytest

from strike_a_pose.train.config import load_config

ROOT = Path(__file__).parents[1]
V3 = "configs/smpl_proc_v3/"
REF = V3 + "ae_l128_direct_ref026.yaml"
S30 = V3 + "ae_l128_direct_e30.yaml"
S30_RUN = "ae-l128-direct-e30-smpl_proc_v3"
R_REC = "docs/results/026-pose-limit/ae-l128-direct-ref026-smpl_proc_v3-20261220T055754Z"
SHA = "d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7"
D_HEAD = {0: 79.0611, 1: 79.5512, 2: 78.2811}
QUEUE = "docs/campaign-scripts/sched028_queue.sh"


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


def _key_lines(path):
    lines = [ln for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]
    return [(ln.split(":", 1)[0], ln) for ln in lines if ln.strip()]


def test_s30_config():
    a = load_config(S30)
    assert a == dataclasses.replace(load_config(REF), run_name=S30_RUN, epochs=30)
    assert a.seed == 0
    assert a.variational is False
    assert a.pose_weight == 10000.0
    assert a.select_weights == "final"
    assert a.early_stop is None
    assert a.lr_schedule == "cosine"
    assert a.score_train_pose is True
    assert a.pose_head_hidden == (256, 256)
    assert a.train_pose_fraction == 1.0


def test_s30_steps():
    with open("splits/smpl_proc_v3.json") as fh:
        n = json.load(fh)["counts"]["train"]["poses"]
    assert n == 6400
    assert math.ceil(n * 8 / 64) * 30 == 24000


def test_s30_differs_only_in_named_lines():
    new, base = _key_lines(S30), _key_lines(REF)
    assert [k for k, _ in new] == [k for k, _ in base]
    base_lines = dict(base)
    for key, line in new:
        if key not in {"run_name", "epochs"}:
            assert line == base_lines[key]
    epochs = dict(new)["epochs"]
    assert epochs.startswith("epochs: 30")
    assert "spec 028" in epochs


def test_reference_record():
    with open(R_REC + "/metrics.json") as fh:
        m = json.load(fh)
    assert m["splits"]["test"]["pose_head"]["mpjpe_mm"] == 79.0611
    assert m["splits"]["val"]["pose_head"]["mpjpe_mm"] == 81.5546
    assert m["train_fit"]["pose_head"]["mpjpe_mm"] == 68.8784
    assert m["train_fit"]["samples"] == 51200
    assert m["selection"]["weights"] == "final"
    assert m["selection"]["epoch"] == 10
    assert m["training"]["steps"] == 8000
    with open(R_REC + "/run_info.json") as fh:
        info = json.load(fh)
    assert info["git"]["commit"] == "d16a744db6a91c44030e18c19af2f9223677cde7"
    assert info["git"]["dirty"] is False
    assert sum(D_HEAD.values()) / 3 == pytest.approx(78.9645, abs=1e-4)
    assert 79.0611 - 68.8784 == pytest.approx(10.1827, abs=1e-9)


def test_run_name_prefixes_disjoint():
    names = [
        S30_RUN,
        "ae-l128-direct-ref026-smpl_proc_v3",
        "ae-l128-direct-poses50-smpl_proc_v3",
        "ae-l128-direct-poses25-smpl_proc_v3",
        "ae-l128-direct-head1024x3-smpl_proc_v3",
        *(f"ae-l128-direct-e10-seed{s}-smpl_proc_v3" for s in (0, 1, 2)),
        "pose-errors-ref026",
        "pose-errors-e30",
    ]
    for a in names:
        for b in names:
            if a != b:
                assert not b.startswith(a + "-2026")


def test_sched028_queue():
    q = ROOT / QUEUE
    assert subprocess.run(["sh", "-n", str(q)]).returncode == 0
    text = q.read_text()
    assert text.count('log "QUEUE_DONE"') == 1
    assert "QUEUE_DONE" in [ln for ln in text.splitlines() if ln.strip()][-1]
    for needle in (
        "data/smpl_queue.lock",
        SHA,
        "data/headz022_anchor.ok",
        "R_REC=" + R_REC,
        "TRAIN_BASE=d16a744",
        "-- src/strike_a_pose/train uv.lock pyproject.toml",
        "MemAvailable",
        "MEM_NEED_MB=8192",
        'memcheck "$2"',
        "MEMORY_STOP",
        "QUEUE_INCOMPLETE",
        "assets/smpl/SMPL_NEUTRAL.npz",
        "resume_tried",
        "checkpoint.pt",
        "runs/stale028",
        "STALE",
        "not counted as OOM",
        "[s]trike-a-pose-train",
        "[s]trike-a-pose-eval",
        "strike-a-pose-eval pose-errors --run-dir",
        '--run-name "$2"',
        "pose_errors.json",
        "pose-errors --help",
        "10000.0",
        "score_train_pose",
    ):
        assert needle in text, needle
    for banned in (
        "--reference-checkpoint",
        "CTRL_RUN",
        "143",
        "MEM_LIMIT_MB",
        "stale026",
        "strike-a-pose-eval sample",
        "strike-a-pose-eval baseline",
        "c5d962c",
    ):
        assert banned not in text, banned
    names = set(re.findall(r"\$c/([A-Za-z0-9_.]+\.yaml)", text))
    assert names == {"ae_l128_direct_ref026.yaml", "ae_l128_direct_e30.yaml"}
    for n in names:
        assert (ROOT / V3 / n).is_file()
    body = text[text.index("pass=0") :]
    order = [
        "ae_l128_direct_ref026.yaml",
        "errors $R $PER",
        "ae_l128_direct_e30.yaml",
        "errors $S $PES",
    ]
    pos = [body.index(o) for o in order]
    assert pos == sorted(pos)
    start = text.index("train() {")
    fn = text[start : text.index("\n}\n", start)]
    assert fn.index("runs/stale028") < fn.index('memcheck "$2"') < fn.index("resume_tried")
    start = text.index("errors() {")
    fn = text[start : text.index("\n}\n", start)]
    assert (
        fn.index("pose_errors.json")
        < fn.index('memcheck "$2"')
        < fn.index("strike-a-pose-eval pose-errors")
    )
