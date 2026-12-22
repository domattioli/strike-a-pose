"""Files of slice 034: beta 0.2 configs, queue, records and no code change (spec 034)."""

import dataclasses
import itertools
import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from strike_a_pose.eval import probe_config, roundtrip_config, sample_config
from strike_a_pose.train.config import load_config

ROOT = Path(__file__).parents[1]
C3 = "configs/smpl_proc_v3/"
C5 = "configs/smpl_proc_v5/"
K48 = C5 + "ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml"
B2 = C5 + "ae_l128_vae_beta0.2_pose_l0.03_k48b2.yaml"
B2_RUN = "ae-l128-vae-beta0.2-pose-l0.03-k48b2-smpl_proc_v5"
R21 = "docs/results/021-generative-pose-vae/"
R33 = "docs/results/033-kept-model-v5/"
V1_REC = R21 + "ae-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T023050Z"
V1_RT = R21 + "roundtrip-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T151454Z"
K_REC = R33 + "ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5-20261221T220833Z"
TRAIN_BASE = "5020624"
SCOPE = "3d52b79"
QUEUE = "docs/campaign-scripts/beta034_queue.sh"
SPEC = "specs/034-beta-up-v5/spec.md"
PLAN = "specs/034-beta-up-v5/plan.md"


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


def _queue_value(name: str) -> str:
    text = (ROOT / QUEUE).read_text()
    m = re.search(r"^" + name + r"=(\S+)", text, re.M)
    assert m, name
    return m.group(1)


def _valid(prior: dict) -> int:
    return prior["n"] - prior["fail_empty"] - prior["fail_area"] - prior["fail_components"]


def test_k48b2_config():
    k = load_config(K48)
    assert load_config(B2) == dataclasses.replace(k, run_name=B2_RUN, beta=0.2)
    new, base = _key_lines(B2), _key_lines(K48)
    assert [key for key, _ in new] == [key for key, _ in base]
    assert new[0][0] == "run_name"
    base_lines = dict(base)
    for key, line in new:
        if key not in ("run_name", "beta"):
            assert line == base_lines[key]
    # from run_name on, comment and blank lines included
    tails = []
    for path in (B2, K48):
        text = Path(path).read_text()
        rest = text[text.index("\nrun_name:") + 1 :].splitlines()
        tails.append([ln for ln in rest if not ln.startswith(("run_name:", "beta:"))])
    assert tails[0] == tails[1]


def test_eval_configs():
    base = sample_config.load_config(C3 + "sample_k48v5.yaml")
    drop = dict(run_name="x", checkpoint="x")
    samples = (
        ("sample_k48b2", 0, "SN"),
        ("sample_repro034", 0, "SR"),
        ("sample_k48v5_fresh034", 1, "FK"),
        ("sample_k48b2_fresh034", 1, "FN"),
    )
    for f, seed, var in samples:
        got = sample_config.load_config(C3 + f + ".yaml")
        assert dataclasses.replace(got, **drop) == dataclasses.replace(base, seed=seed, **drop), f
        assert got.run_name == _queue_value(var), f
    p = probe_config.load_config(C3 + "probe_k48v5.yaml")
    q = probe_config.load_config(C3 + "probe_k48b2.yaml")
    assert dataclasses.replace(p, **drop) == dataclasses.replace(q, **drop)
    assert q.run_name == _queue_value("PN")
    drop = dict(run_name="x", sample_run="x", probe_run="x")
    r = roundtrip_config.load_config(C3 + "roundtrip_k48v5.yaml")
    t = roundtrip_config.load_config(C3 + "roundtrip_k48b2.yaml")
    assert dataclasses.replace(r, **drop) == dataclasses.replace(t, **drop)
    assert t.run_name == _queue_value("RN")
    for f in [s[0] for s in samples] + ["probe_k48b2"]:
        raw = yaml.safe_load((ROOT / C3 / (f + ".yaml")).read_text())
        assert raw["dataset_dir"] == "data/generated/smpl_proc_v3"
        assert raw["split_file"] == "splits/smpl_proc_v3.json"


def test_reference_records():
    k = _json(K_REC + "/metrics.json")
    assert k["splits"]["test"]["pose_head"]["mpjpe_mm"] == 51.8941
    assert k["splits"]["test"]["image"]["ae"]["image_mse"] == 0.00146938
    assert k["training"]["steps"] == 48000
    v1 = _json(V1_REC + "/metrics.json")
    assert v1["splits"]["test"]["pose_head"]["mpjpe_mm"] == 64.8024
    assert v1["splits"]["test"]["image"]["ae"]["image_mse"] == 0.00169166
    k0 = _json(_queue_value("K_REC") + "/samples.json")
    assert _valid(k0["sets"]["vae_prior"]) == 341
    assert _valid(_json(V1_RT + "/samples.json")["sets"]["vae_prior"]) == 426
    assert _valid(_json(_queue_value("S_REC") + "/samples.json")["sets"]["vae_prior"]) == 211
    assert _json(K_REC + "/run_info.json")["dataset"]["checksums_sha256"] == _queue_value("PIX5")
    assert _json(V1_REC + "/run_info.json")["dataset"]["checksums_sha256"] == _queue_value("PIX3")


def test_rule_numbers():
    plan = (ROOT / PLAN).read_text()
    assert "S_BAR, S_UNIT = 9.0, 4.5" in plan
    assert "M, U = 4.2, 2.09" in plan
    spec = (ROOT / SPEC).read_text()
    for needle in ("9.0", "4.5", "46.1 %", "0.00169166", "0.00154285", "0.00177624"):
        assert needle in spec, needle
    assert round(1.05 * 0.00146938, 8) == 0.00154285
    assert round(1.05 * 0.00169166, 8) == 0.00177624
    assert round(100 * 426 / 1024 + 4.5, 1) == 46.1


def test_run_name_prefixes_disjoint():
    names = [_queue_value(v) for v in ("N", "K", "S", "FN", "FK", "SN", "SR", "PN", "RN")]
    assert len(set(names)) == 9
    assert names[0] == B2_RUN
    for d in ("smpl_proc_v3", "smpl_proc_v5"):
        for f in sorted((ROOT / "configs" / d).glob("*.yaml")):
            raw = yaml.safe_load(f.read_text())
            if isinstance(raw, dict) and "run_name" in raw:
                names.append(raw["run_name"])
    for a, b in itertools.permutations(names, 2):
        assert not b.startswith(a + "-202"), (a, b)


def test_beta034_queue():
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
        "PROBE_LATEST_S=3600",
        "TRAIN_BASE=" + TRAIN_BASE,
        'SEEDS="1 2 3 4"',
        "ANCHOR_OK",
        "runs/stale034",
        "resume_tried",
        "/proc/sys/kernel/random/boot_id",
        "data/repro034.override",
        "data/nofresh034.override",
    ):
        assert needle in text, needle
    for banned in ("stale033", "pose-errors", "fitted-prior", "rm -rf", "stop_after_epoch"):
        assert banned not in text, banned
    for ln in lines:
        if "strike-a-pose-eval" in ln and "[s]trike-a-pose-eval" not in ln:
            assert "$c5" not in ln and "$V5" not in ln, ln  # never loads v5's train split
    body = lines[lines.index("pass=0") :]

    def first(needle: str, exact: bool = False) -> int:
        for i, ln in enumerate(body):
            if (ln == needle) if exact else (needle in ln):
                return i
        raise AssertionError(needle)

    pos = [
        first("gen $c3"),
        first("c0 $V3"),
        first("k0", True),
        first("gen $c5"),
        first("c0 $V5"),
        first("train $c5"),
        first("evaluate", True),
    ]
    assert pos == sorted(set(pos))

    def call_h0(fn: str, start: int = 0) -> int:
        m = re.compile(r"^\s+h0$", re.M).search(fn, start)
        assert m, "h0"
        return m.start()

    fn = _body(text, "evaluate() {")
    fresh_at = fn.index("fresh $FN")
    order = [
        fresh_at,
        call_h0(fn, fresh_at),
        fn.index("strike-a-pose-eval sample --config $c3/sample_k48b2.yaml"),
        fn.index("PROBE_LATEST_S"),
        fn.index("strike-a-pose-eval probe"),
        fn.index("strike-a-pose-eval round-trip"),
    ]
    assert order == sorted(order)
    fn = _body(text, "\nfresh() {")
    assert call_h0(fn) < fn.index("strike-a-pose-eval sample")
    fn = _body(text, "h0() {")
    assert fn.index('grep -qxF "$key"') < fn.index("strike-a-pose-eval sample")
    assert '"$e" != "$old"' in fn


def test_h0_key_is_the_machine():
    fn = _body((ROOT / QUEUE).read_text(), "h0() {")
    m = re.search(r'^\s+key="([^"]*)"$', fn, re.M)
    assert m
    for part in ("$BOOT", "$CPU", "$KERNEL"):
        assert part in m.group(1), part
    uses = [ln.strip() for ln in fn.splitlines() if "data/repro034.override" in ln]
    reads = [ln for ln in uses if not ln.startswith("log ")]
    assert len(reads) == 1
    assert reads[0].startswith('if grep -qsF "$BOOT" data/repro034.override;')


def test_queue_matches_plan():
    """The queue is the plan's queue text with the Markdown indent (4 spaces) removed."""
    plan = (ROOT / PLAN).read_text().splitlines()
    start = plan.index("    #!/bin/sh")
    end = plan.index('    log "QUEUE_DONE"')
    text = "\n".join(ln[4:] for ln in plan[start : end + 1]) + "\n"
    assert (ROOT / QUEUE).read_text() == text


def test_no_code_change_034():
    # spec 034 FR-003: nothing under src/, no lock change, no split change; training code as 031
    if not _git_ok("cat-file", "-e", SCOPE):
        pytest.skip(f"{SCOPE} not available")
    assert _git_ok("diff", "--quiet", SCOPE, "--", "src/", "uv.lock", "pyproject.toml", "splits/")
    if not _git_ok("cat-file", "-e", TRAIN_BASE):
        pytest.skip(f"{TRAIN_BASE} not available")
    assert _git_ok(
        "diff", "--quiet", TRAIN_BASE, "--", "src/strike_a_pose/train", "uv.lock", "pyproject.toml"
    )
