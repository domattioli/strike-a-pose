"""Files of slice 033: kept-model configs, queue and variational disk loader (spec 033)."""

import csv
import dataclasses
import itertools
import json
import math
import re
import subprocess
from pathlib import Path

import pytest
import torch
import yaml

from strike_a_pose.data import make_split, write_split
from strike_a_pose.datagen.io import load_manifest
from strike_a_pose.eval import probe_config, roundtrip_config, sample_config
from strike_a_pose.train import trainer
from strike_a_pose.train.config import config_from_dict, load_config
from strike_a_pose.train.disk_images import PACKED
from strike_a_pose.train.trainer import resume_training, run_training

ROOT = Path(__file__).parents[1]
FIX = ROOT / "configs" / "ae_fixture.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "smpl_fixture"
C3 = "configs/smpl_proc_v3/"
C5 = "configs/smpl_proc_v5/"
V1 = C3 + "ae_l128_vae_beta0.1_pose_l0.03.yaml"
K48 = C5 + "ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml"
K48_RUN = "ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5"
SAMPLE_E10 = C3 + "sample_l128_vae_beta0.1_pose_l0.03_e10.yaml"
R21 = "docs/results/021-generative-pose-vae/"
V1_REC = R21 + "ae-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T023050Z"
V1_RT = R21 + "roundtrip-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T151454Z"
S_REC = (
    "docs/results/022-head-on-z/"
    "sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z"
)
P_REC = "docs/results/032-poses-v5/ae-l128-direct-p48v5-smpl_proc_v5-20261221T152128Z"
TRAIN_BASE = "5020624"
SCOPE = "d1195d8"
QUEUE = "docs/campaign-scripts/kept033_queue.sh"
PLAN = "specs/033-kept-model-v5/plan.md"
HEAD = dict(
    epochs=3,
    channels=[4] * 6,
    latent_dim=8,
    variational=True,
    beta=0.1,
    pose_weight=0.03,
    select_weights="best_val",
    score_train_pose=True,
    context_pca_k=None,
    eval_splits=["val"],
    figure_split="val",
)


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


def _json(path):
    return json.loads((ROOT / path).read_text())


def _rows(path):
    with open(ROOT / path, newline="") as fh:
        return list(csv.DictReader(fh))


def _vary(monkeypatch, module):
    """Noise on the world joints (the fixture train pose has none that varies), as
    ``tests/test_disk_images.py``: the same values for every trainer module patched."""
    real = module.load_split

    def noisy(*args, **kw):
        a = real(*args, **kw)
        if "joints_world" in a:
            g = torch.Generator().manual_seed(7)
            a["joints_world"] += 0.05 * torch.randn(a["joints_world"].shape, generator=g)
        return a

    monkeypatch.setattr(module, "load_split", noisy)


def _hist(d: Path) -> list[dict]:
    with open(d / "history.csv", newline="") as fh:
        return [{k: v for k, v in r.items() if k != "epoch_s"} for r in csv.DictReader(fh)]


def _weights(d: Path, name: str) -> dict:
    ck = torch.load(d / name, map_location="cpu", weights_only=True)
    return {k: ck[k] for k in ("model", "pose_head") if k in ck}


def _same_weights(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(
        a[k].keys() == b[k].keys() and all(torch.equal(a[k][n], b[k][n]) for n in a[k]) for k in a
    )


def _vae_cfg(tmp_path, **kw):
    """Fixture config with a val pose, the variational recipe of spec 021 at small scale."""
    split = tmp_path / "s.json"
    if not split.exists():
        write_split(make_split(load_manifest(FIXTURE), 0, (0.5, 0.5, 0.0)), split)
    raw = {**load_config(FIX).to_dict(), **HEAD, "split_file": str(split), **kw}
    return config_from_dict(raw)


def _check_same(mem: Path, dsk: Path):
    assert (mem / "metrics.json").read_bytes() == (dsk / "metrics.json").read_bytes()
    assert _hist(mem) == _hist(dsk)
    rows = _hist(dsk)
    assert len(rows) == 3
    assert all(r["train_kl"] != "" for r in rows)
    for name in ("checkpoint.pt", "best.pt"):
        assert _same_weights(_weights(mem, name), _weights(dsk, name)), name
    assert not (dsk / PACKED).exists()


def test_vae_disk_run_equals_memory_run(tmp_path, monkeypatch):
    _vary(monkeypatch, trainer)
    mem = run_training(_vae_cfg(tmp_path, run_root=str(tmp_path / "m")))
    dsk = run_training(_vae_cfg(tmp_path, train_images="disk", run_root=str(tmp_path / "d")))
    _check_same(mem, dsk)


def test_vae_disk_resume_equals_memory_run(tmp_path, monkeypatch):
    _vary(monkeypatch, trainer)
    mem = run_training(_vae_cfg(tmp_path, run_root=str(tmp_path / "m")))
    cfg = _vae_cfg(tmp_path, train_images="disk", run_root=str(tmp_path / "d"))
    d = run_training(cfg, stop_after_epoch=1)
    assert (d / PACKED).exists()  # a stopped session leaves the pack
    resume_training(d)
    _check_same(mem, d)


def test_k48v5_config():
    k = load_config(K48)
    v1 = load_config(V1)
    assert k == dataclasses.replace(
        v1,
        run_name=K48_RUN,
        dataset_dir="data/generated/smpl_proc_v5",
        split_file="splits/smpl_proc_v5.json",
        epochs=15,
        early_stop=None,
        score_train_pose=True,
        train_images="disk",
    )
    assert v1.train_images == "memory"
    new, base = _key_lines(K48), _key_lines(V1)
    assert [key for key, _ in new] == [key for key, _ in base] + [
        "score_train_pose",
        "train_images",
    ]
    base_lines = dict(base)
    named = {
        "run_name",
        "dataset_dir",
        "split_file",
        "epochs",
        "early_stop",
        "score_train_pose",
        "train_images",
    }
    for key, line in new:
        if key not in named:
            assert line == base_lines[key]
    new_lines = dict(new)
    assert "spec 033" in new_lines["epochs"]
    assert new_lines["early_stop"].startswith("early_stop: null")
    assert new_lines["train_images"].startswith("train_images: disk")


def test_k48v5_steps():
    s3, s5 = _json("splits/smpl_proc_v3.json"), _json("splits/smpl_proc_v5.json")
    t3, t5 = s3["poses"]["train"], s5["poses"]["train"]
    assert (len(t3), len(t5)) == (6400, 25600)
    assert math.ceil(len(t3) * 8 / 64) * 60 == 48000 == math.ceil(len(t5) * 8 / 64) * 15
    for part in ("val", "test"):
        assert s3["poses"][part] == s5["poses"][part]
    assert set(t3) <= set(t5)


_PLACEHOLDERS = dict(run_name="x", checkpoint="x")


def test_eval_configs():
    base = sample_config.load_config(C3 + "sample_l128_vae_beta0.1_pose_l0.03_e10.yaml")
    for f in ("sample_k48v5.yaml", "sample_repro033.yaml"):
        got = sample_config.load_config(C3 + f)
        assert dataclasses.replace(got, **_PLACEHOLDERS) == dataclasses.replace(
            base, **_PLACEHOLDERS
        )
    p = probe_config.load_config(C3 + "probe.yaml")
    q = probe_config.load_config(C3 + "probe_k48v5.yaml")
    assert dataclasses.replace(p, **_PLACEHOLDERS) == dataclasses.replace(q, **_PLACEHOLDERS)
    drop = dict(run_name="x", sample_run="x", probe_run="x")
    r = roundtrip_config.load_config(C3 + "roundtrip_l128_vae_beta0.1_pose_l0.03.yaml")
    t = roundtrip_config.load_config(C3 + "roundtrip_k48v5.yaml")
    assert dataclasses.replace(r, **drop) == dataclasses.replace(t, **drop)
    for f in ("sample_k48v5", "sample_repro033", "probe_k48v5"):
        raw = yaml.safe_load((ROOT / C3 / (f + ".yaml")).read_text())
        assert raw["dataset_dir"] == "data/generated/smpl_proc_v3"
        assert raw["split_file"] == "splits/smpl_proc_v3.json"
    assert sample_config.load_config(C3 + "sample_k48v5.yaml").run_name == "sample-k48v5-on-v3"
    assert (
        sample_config.load_config(C3 + "sample_repro033.yaml").run_name == "sample-v1short-repro033"
    )
    assert probe_config.load_config(C3 + "probe_k48v5.yaml").run_name == "probe-k48v5-on-v3"
    assert roundtrip_config.load_config(C3 + "roundtrip_k48v5.yaml").run_name == (
        "roundtrip-k48v5-on-v3"
    )


def _queue_value(name: str) -> str:
    text = (ROOT / QUEUE).read_text()
    m = re.search(r"^" + name + r"=(\S+)", text, re.M)
    assert m, name
    return m.group(1)


def test_reference_records():
    m = _json(V1_REC + "/metrics.json")
    assert m["splits"]["test"]["pose_head"]["mpjpe_mm"] == 64.8024
    assert m["splits"]["val"]["pose_head"]["mpjpe_mm"] == 66.7913
    assert m["splits"]["test"]["image"]["ae"]["image_mse"] == 0.00169166
    assert m["training"]["steps"] == 48000
    assert m["training"]["stopped_early"] is None
    assert "train_fit" not in m
    row = _rows(V1_REC + "/history.csv")[0]
    assert row["train_loss"] == "0.032752814"
    assert row["train_kl"] == "237.78282"
    assert _json(V1_REC + "/run_info.json")["dataset"]["checksums_sha256"] == _queue_value("PIX3")
    s = _json(R21 + "sample-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T150937Z/samples.json")
    rt = _json(V1_RT + "/samples.json")
    for prior in (s["sets"]["vae_prior"], rt["sets"]["vae_prior"]):
        assert prior["fail_area"] == 154
        assert prior["fail_components"] == 444
    assert s["criteria"]["area_bounds_px"] == [2642.0, 4662.0]
    short = _json(S_REC + "/samples.json")["sets"]["vae_prior"]
    assert short["n"] - short["fail_empty"] - short["fail_area"] - short["fail_components"] == 211
    p = _json(P_REC + "/metrics.json")
    assert p["splits"]["test"]["pose_head"]["mpjpe_mm"] == 48.787
    assert p["train_fit"]["pose_head"]["mpjpe_mm"] == 42.3713
    assert _json(P_REC + "/run_info.json")["dataset"]["checksums_sha256"] == _queue_value("PIX5")


def test_run_name_prefixes_disjoint():
    names = [_queue_value(v) for v in ("K", "B", "S", "SK", "SR", "PK", "RK")]
    assert len(set(names)) == 7
    assert names[0] == K48_RUN
    for d in ("smpl_proc_v3", "smpl_proc_v5"):
        for f in sorted((ROOT / "configs" / d).glob("*.yaml")):
            raw = yaml.safe_load(f.read_text())
            if isinstance(raw, dict) and "run_name" in raw:
                names.append(raw["run_name"])
    for a, b in itertools.permutations(names, 2):
        assert not b.startswith(a + "-2026"), (a, b)


def test_kept033_queue():
    q = ROOT / QUEUE
    assert subprocess.run(["sh", "-n", str(q)]).returncode == 0
    text = q.read_text()
    lines = text.splitlines()
    assert text.count('log "QUEUE_DONE"') == 1
    assert 'log "QUEUE_DONE"' == [ln for ln in lines if ln.strip()][-1]
    for needle in (
        "data/smpl_queue.lock",
        "MEM_NEED_MB=9728",
        "DISK_NEED_MB=17408",
        "PROBE_LATEST_S=3900",
        "TRAIN_BASE=" + TRAIN_BASE,
        "PIX3=",
        "PIX5=",
        "ANCHOR_OK",
        "runs/stale033",
        "resume_tried",
        "data/repro033.override",
        "data/base033.override",
        "stop_after_epoch=1",
        'train_images="disk"',
        "rel <= 0.03",
    ):
        assert needle in text, needle
    for banned in ("stale032", "pose-errors", "fitted-prior", "rm -rf"):
        assert banned not in text, banned
    for ln in lines:
        if "strike-a-pose-eval" in ln and "[s]trike-a-pose-eval" not in ln:
            assert "$c5" not in ln and "$V5" not in ln, ln  # never loads v5's train split
    start = lines.index("pass=0")
    body = lines[start:]

    def first(needle: str, exact: bool = False) -> int:
        for i, ln in enumerate(body):
            if (ln == needle) if exact else (needle in ln):
                return i
        raise AssertionError(needle)

    pos = [
        first("gen $c3"),
        first("c0 $V3"),
        first("h0", True),
        first("b0", True),
        first("gen $c5"),
        first("c0 $V5"),
        first("train $c5"),
        first("evaluate", True),
    ]
    assert pos == sorted(set(pos))
    fn = _body(text, "evaluate() {")
    assert (
        fn.index("strike-a-pose-eval sample")
        < fn.index("PROBE_LATEST_S")
        < fn.index("strike-a-pose-eval probe")
        < fn.index("strike-a-pose-eval round-trip")
    )


def test_queue_matches_plan():
    """The queue is the plan's queue text with the Markdown indent (4 spaces) removed."""
    plan = (ROOT / PLAN).read_text().splitlines()
    start = plan.index("    #!/bin/sh")
    end = plan.index('    log "QUEUE_DONE"')
    text = "\n".join(ln[4:] for ln in plan[start : end + 1]) + "\n"
    assert (ROOT / QUEUE).read_text() == text


def test_no_code_change_033():
    # spec 033 FR-003: nothing under src/, no lock change, no split change; training code as 031
    if not _git_ok("cat-file", "-e", SCOPE):
        pytest.skip(f"{SCOPE} not available")
    assert _git_ok("diff", "--quiet", SCOPE, "--", "src/", "uv.lock", "pyproject.toml", "splits/")
    if not _git_ok("cat-file", "-e", TRAIN_BASE):
        pytest.skip(f"{TRAIN_BASE} not available")
    assert _git_ok(
        "diff", "--quiet", TRAIN_BASE, "--", "src/strike_a_pose/train", "uv.lock", "pyproject.toml"
    )
