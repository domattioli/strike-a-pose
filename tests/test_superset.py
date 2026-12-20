"""Superset split and check: prefix property, extend_split, C0 report, CLI (spec 029 FR-001, FR-002)."""  # noqa: E501

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from strike_a_pose.data import PoseImageDataset, load_split, make_split, write_split
from strike_a_pose.data.split import (
    SplitError,
    check_split_for,
    manifest_content_sha256,
    manifest_sha256,
)
from strike_a_pose.data.superset import (
    extend_split,
    manifests_compatible,
    pose_counts,
    superset_report,
)
from strike_a_pose.datagen import cli
from strike_a_pose.datagen.config import config_from_dict
from strike_a_pose.datagen.generate import generate_dataset
from strike_a_pose.datagen.io import load_manifest, read_json, write_json
from strike_a_pose.datagen.procedural import ARMSDOWN_VERSION, sample_procedural_poses


def _gen(tmp_path, npz, name, n, seed=0, focal=80.0):
    cfg = config_from_dict({
        "dataset_name": name, "pose_source": "procedural", "output_root": str(tmp_path / "gen"),
        "smpl_model_path": str(npz), "num_poses": n, "image": {"height": 64, "width": 48},
        "camera_ring": {"count": 8, "distance_m": 3.5, "height_m": 0.0, "focal_px": focal},
    })  # fmt: skip
    return generate_dataset(cfg, seed)


@pytest.fixture
def pair(tmp_path, synthetic_smpl_npz):
    """(base dir, base split path, base split, ext dir) of a 4-pose base and a 6-pose superset."""
    base = _gen(tmp_path, synthetic_smpl_npz, "base", 4)
    split = make_split(load_manifest(base), 0, (0.5, 0.25, 0.25))
    path = tmp_path / "base.json"
    write_split(split, path)
    ext = _gen(tmp_path, synthetic_smpl_npz, "ext", 6)
    return base, path, split, ext


def _ext_split(tmp_path, base_split, ext, name="ext.json"):
    path = tmp_path / name
    write_split(extend_split(base_split, load_manifest(ext)), path)
    return path


def test_sampler_prefix():
    for n, k in ((12, 5), (40, 17), (8001, 3)):
        assert sample_procedural_poses(n, 0)[:k] == sample_procedural_poses(k, 0)
    assert sample_procedural_poses(40, 3)[:17] == sample_procedural_poses(17, 3)
    a = sample_procedural_poses(12, 0, ARMSDOWN_VERSION)[:5]
    assert a == sample_procedural_poses(5, 0, ARMSDOWN_VERSION)


def test_extend_split(tmp_path, pair):
    base, base_path, base_split, ext = pair
    m = load_manifest(ext)
    s = extend_split(base_split, m)
    assert s["algorithm"] == "superset-v1"
    assert s["split_version"] == 2
    assert s["poses"]["val"] == base_split["poses"]["val"]
    assert s["poses"]["test"] == base_split["poses"]["test"]
    assert s["poses"]["train"] == sorted(base_split["poses"]["train"] + [4, 5])
    assert s["manifest_content_sha256"] == manifest_content_sha256(m)
    assert s["seed"] == 0
    for k, v in s["poses"].items():
        assert s["counts"][k] == {"poses": len(v), "samples": len(v) * 8}
    assert sum(s["fractions"].values()) == pytest.approx(1.0, abs=1e-12)
    path = _ext_split(tmp_path, base_split, ext)
    loaded = load_split(path)
    assert (
        check_split_for(loaded, manifest_sha256(ext), manifest_content_sha256(m), pose_counts(m))
        == []
    )
    a = PoseImageDataset(ext, split="test", split_file=path)
    b = PoseImageDataset(base, split="test", split_file=base_path)
    assert a.sample_ids == b.sample_ids


def test_extend_split_errors(tmp_path, pair, synthetic_smpl_npz):
    base, _, base_split, _ = pair
    short = _gen(tmp_path, synthetic_smpl_npz, "short", 3)
    with pytest.raises(SplitError):
        extend_split(base_split, load_manifest(short))
    with pytest.raises(SplitError):
        extend_split(base_split, load_manifest(base))


def test_manifests_compatible(tmp_path, pair, synthetic_smpl_npz):
    base, _, _, ext = pair
    bm = load_manifest(base)
    assert manifests_compatible(bm, load_manifest(ext)) == []
    seed1 = _gen(tmp_path, synthetic_smpl_npz, "seed1", 6, seed=1)
    assert "seed differs" in manifests_compatible(bm, load_manifest(seed1))
    f81 = _gen(tmp_path, synthetic_smpl_npz, "f81", 6, focal=81.0)
    errs = manifests_compatible(bm, load_manifest(f81))
    assert "config.camera_ring differs" in errs
    assert "cameras differs" in errs


def test_superset_report_common(tmp_path, pair):
    base, base_path, base_split, ext = pair
    path = _ext_split(tmp_path, base_split, ext)
    r = superset_report(base, base_path, ext, path)
    assert r["c0"] == "COMMON"
    assert r["common_test"] is True
    assert r["superset"] is True
    assert r["manifest_problems"] == []
    assert r["split_problems"] == []
    for name, c in r["samples"].items():
        assert c["compared"] == c["present"] == c["labels_equal"] == c["image_equal"]
        assert c["compared"] == c["mask_equal"] > 0
        assert c["files_hashed"] is (name in ("val", "test"))
    sm = r["split_match"]
    assert (sm["new_poses"], sm["new_first"], sm["new_last"]) == (2, 4, 5)
    assert sm["new_contiguous"] is True
    assert r["extended"]["split_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def _copy(tmp_path, ext, name):
    dst = tmp_path / name
    shutil.copytree(ext, dst)
    return dst


def test_superset_report_not_common(tmp_path, pair, synthetic_smpl_npz):
    base, base_path, base_split, ext = pair
    # (a) another seed: the poses differ
    other = _gen(tmp_path, synthetic_smpl_npz, "ext1", 6, seed=1)
    other_split = _ext_split(tmp_path, base_split, other, "ext1.json")
    r = superset_report(base, base_path, other, other_split)
    assert r["c0"] == "NOT_COMMON"
    assert "seed differs" in r["manifest_problems"]
    assert r["samples"]["test"]["labels_equal"] < r["samples"]["test"]["compared"]
    # (b) one test image changed on disk, checksums.json untouched
    path = _ext_split(tmp_path, base_split, ext)
    bad = _copy(tmp_path, ext, "bad_img")
    sid = next(
        s["id"] for s in load_manifest(base)["samples"]
        if int(s["id"].split("_")[0]) in base_split["poses"]["test"]
    )  # fmt: skip
    png = bad / "samples" / f"{sid}.png"
    im = Image.open(png).convert("RGB")
    px = im.getpixel((0, 0))
    im.putpixel((0, 0), tuple((v + 1) % 256 for v in px))
    im.save(png)
    r = superset_report(base, base_path, bad, path)
    c = r["samples"]["test"]
    assert r["c0"] == "NOT_COMMON"
    assert c["image_equal"] == c["compared"] - 1
    # (c) one train checksum changed: C0 holds, SUPERSET does not
    bad = _copy(tmp_path, ext, "bad_ck")
    train_sid = next(
        s for s in load_manifest(base)["samples"]
        if int(s["id"].split("_")[0]) in base_split["poses"]["train"]
    )  # fmt: skip
    ck = read_json(bad / "checksums.json")
    ck[train_sid["image"]] = "0" * 64
    write_json(bad / "checksums.json", ck)
    r = superset_report(base, base_path, bad, path)
    assert r["c0"] == "COMMON"
    assert r["superset"] is False
    assert r["samples"]["train"]["image_equal"] == r["samples"]["train"]["compared"] - 1


def test_cli_extend_and_check(tmp_path, pair, capsys):
    base, base_path, _, ext = pair
    out = str(tmp_path / "x.json")
    rep = str(tmp_path / "rep.json")
    argv = ["extend-split", str(ext), "--base-split", str(base_path), "--out", out]
    assert cli.main(argv) == 0
    assert "superset-v1" in capsys.readouterr().out
    assert cli.main(argv) == 4
    check = ["check-superset", "--base-dir", str(base), "--base-split", str(base_path),
             "--dir", str(ext), "--split", out, "--out", rep]  # fmt: skip
    assert cli.main(check) == 0
    assert "C0 COMMON" in capsys.readouterr().out
    assert '"common_test": true' in Path(rep).read_text()
    assert cli.main(check) == 4
    assert cli.main([*check, "--overwrite"]) == 0


def test_superset_not_imported_by_trainer():
    code = (
        "import sys, strike_a_pose.data, strike_a_pose.train.trainer; "
        "sys.exit('strike_a_pose.data.superset' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
