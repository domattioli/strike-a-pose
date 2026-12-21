"""Files of slice 031: run L config and queue (spec 031 FR-006)."""

import csv
import dataclasses
import hashlib
import itertools
import json
import re
import subprocess
from pathlib import Path

import pytest

from strike_a_pose.train.config import load_config

ROOT = Path(__file__).parents[1]
V4 = "configs/smpl_proc_v4/"
P24 = V4 + "ae_l128_direct_p24.yaml"
PD = V4 + "ae_l128_direct_p24_disk.yaml"
L_RUN = "ae-l128-direct-p24disk-smpl_proc_v4"
R1_RUN = "ae-l128-direct-p24mem1-smpl_proc_v4"
Q_REC = "docs/results/029-more-poses/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z"
PIX = "1ef459d2df83acca1e39041823c0f43b3e51a8407f6dcd364904d11cccd3ca49"
QUEUE = "docs/campaign-scripts/loader031_queue.sh"
PLAN = "specs/031-disk-loader/plan.md"
IMPL = "5020624"
ALLOWED_TRAIN = {
    "src/strike_a_pose/train/config.py",
    "src/strike_a_pose/train/trainer.py",
    "src/strike_a_pose/train/disk_images.py",
}


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)  # config paths are repo-relative


def _key_lines(path):
    lines = [ln for ln in Path(path).read_text().splitlines() if not ln.startswith("#")]
    return [(ln.split(":", 1)[0], ln) for ln in lines if ln.strip()]


def _body(text: str, head: str, end: str = "\n}\n") -> str:
    start = text.index(head)
    return text[start : text.index(end, start)]


def test_disk_config():
    a = load_config(PD)
    base = load_config(P24)
    assert a == dataclasses.replace(base, run_name=L_RUN, train_images="disk")
    assert base.train_images == "memory"
    assert a.context_pca_k is None
    assert a.seed == 0
    assert a.epochs == 15
    assert a.score_train_pose is True


def test_disk_config_differs_only_in_named_lines():
    new, base = _key_lines(PD), _key_lines(P24)
    assert [k for k, _ in new] == [k for k, _ in base] + ["train_images"]
    base_lines = dict(base)
    for key, line in new:
        if key not in {"run_name", "train_images"}:
            assert line == base_lines[key]
    line = dict(new)["train_images"]
    assert line.startswith("train_images: disk")
    assert "spec 031" in line


def test_reference_record():
    with open(Q_REC + "/metrics.json") as fh:
        m = json.load(fh)
    assert m["splits"]["test"]["pose_head"]["mpjpe_mm"] == 58.1753
    assert m["splits"]["val"]["pose_head"]["mpjpe_mm"] == 59.9739
    assert m["train_fit"]["pose_head"]["mpjpe_mm"] == 48.9917
    assert m["training"]["steps"] == 24000
    assert m["selection"]["weights"] == "final"
    assert m["selection"]["epoch"] == 15
    with open(Q_REC + "/history.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 15
    assert sum(float(r["epoch_s"]) for r in rows) / 15 == pytest.approx(722.1133, abs=1e-3)
    assert {k: v for k, v in rows[0].items() if k != "epoch_s"} == {
        "epoch": "1",
        "train_loss": "5603.4068",
        "val_loss": "0.0079580396",
        "lr": "0.000989087",
        "train_recon": "0.01201264",
        "train_kl": "",
        "train_pose": "0.56033948",
        "train_grad": "",
    }
    with open(Q_REC + "/run_info.json") as fh:
        info = json.load(fh)
    assert info["peak_rss_mb"] == 7436.6
    assert info["dataset"]["checksums_sha256"] == PIX
    sha = hashlib.sha256((ROOT / "splits/smpl_proc_v4.json").read_bytes()).hexdigest()
    assert info["split_file"]["sha256"] == sha


def test_run_name_prefixes_disjoint():
    names = [
        L_RUN,
        R1_RUN,
        "ae-l128-direct-p24-smpl_proc_v4",
        "ae-l128-direct-p48-smpl_proc_v4",
        "ae-l128-direct-e30-smpl_proc_v3",
        "pose-errors-p24",
        "pose-errors-p48",
    ]
    for a, b in itertools.permutations(names, 2):
        assert not b.startswith(a + "-2026")


def test_loader031_queue():
    q = ROOT / QUEUE
    assert subprocess.run(["sh", "-n", str(q)]).returncode == 0
    text = q.read_text()
    assert text.count('log "QUEUE_DONE"') == 1
    assert "QUEUE_DONE" in [ln for ln in text.splitlines() if ln.strip()][-1]
    for needle in (
        "data/smpl_queue.lock",
        "MEM_NEED_MB=9728",
        "DISK_NEED_MB=12288",
        "MemAvailable",
        "MEMORY_STOP",
        "QUEUE_INCOMPLETE",
        "STALE",
        "not counted as OOM",
        "runs/stale031",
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
        "PIX=" + PIX,
        "IMPL=" + IMPL,
        "-- src/strike_a_pose/train uv.lock pyproject.toml",
        "--config $c4/generate.yaml --seed 0",
        "--overwrite",
        '"complete": true',
        "n==12800",
        "*15==24000",
        "git ls-files --error-unmatch $SP4",
        "stop_after_epoch=1",
        "with_overrides(run_name=sys.argv[2])",
        "epoch_s",
        "data/default031.override",
        "data/loader031.override",
        "PROBE=data/probe031.json",
        "data/probe031.u8",
        "204800",
        "/proc/sys/vm/drop_caches",
        "os.remove(path)",
        'train_images="disk"',
        "context_pca_k is None",
    ):
        assert needle in text, needle
    for banned in (
        "stale030",
        "IMPL_COMMIT",
        "TRAIN_BASE=d16a744",
        "superset030",
        "check-superset",
        "pose-errors",
        "rm -rf",
        "--force",
    ):
        assert banned not in text, banned
    names = set(re.findall(r"\$c4/([A-Za-z0-9_.]+\.yaml)", text))
    assert names == {"generate.yaml", "ae_l128_direct_p24.yaml", "ae_l128_direct_p24_disk.yaml"}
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
        first("pix", True),
        first("e1 $c4/ae_l128_direct_p24.yaml $R1 R1"),
        first("e1 $PD $L L1"),
        first("train $PD $L"),
        first("done_one $L && probe"),
    ]
    assert pos == sorted(set(pos))
    fn = _body(text, "e1() {")
    assert (
        fn.index("runs/stale031")
        < fn.index("memcheck")
        < fn.index("stop_after_epoch=1")
        < fn.index('row1 "$d"')
        < fn.index('"$4"')
        < fn.rindex("exit 1")
    )
    fn = _body(text, "train() {")
    assert fn.index("runs/stale031") < fn.index('memcheck "$2"') < fn.index("resume_tried")
    fn = _body(text, "probe() {")
    assert (
        fn.index("memcheck")
        < fn.index("drop_caches")
        < fn.index("cold_read_s")
        < fn.index("os.remove(path)")
    )
    # lead ruling 3: no cache drop means "not measured", never a failed queue
    assert "except OSError:" in fn
    assert '"not measured"' in fn
    fn = _body(text, "gen() {")
    assert fn.index('"complete": true') < fn.index("memcheck") < fn.index("--overwrite")


def test_queue_matches_plan():
    """The queue is the plan's queue text with the Markdown indent (4 spaces) removed."""
    plan = (ROOT / PLAN).read_text().splitlines()
    start = plan.index("    #!/bin/sh")
    end = plan.index('    log "QUEUE_DONE"')
    text = "\n".join(ln[4:] for ln in plan[start : end + 1]) + "\n"
    assert (ROOT / QUEUE).read_text() == text


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def test_train_base_031():
    if _git("cat-file", "-e", IMPL).returncode != 0:
        pytest.skip(f"{IMPL} not available")
    paths = ["src/strike_a_pose/train", "uv.lock", "pyproject.toml"]
    assert _git("diff", "--quiet", IMPL, "--", *paths).returncode == 0
    if _git("cat-file", "-e", "d16a744").returncode != 0:
        pytest.skip("d16a744 not available")
    names = set(_git("diff", "--name-only", "d16a744", IMPL, "--", *paths).stdout.split())
    assert names <= ALLOWED_TRAIN
