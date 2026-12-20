"""Superset datasets (spec 029): a split that keeps a base dataset's val and test poses and puts
every new pose in train, and a check that the base samples inside the larger dataset are
byte-identical (rule C0). Torch-free; not imported by ``strike_a_pose.data``."""

from pathlib import Path

from strike_a_pose.datagen.assets import sha256_file
from strike_a_pose.datagen.io import load_manifest, read_json

from .split import (
    SPLIT_VERSION,
    SPLITS,
    UNIT,
    SplitError,
    check_split_for,
    load_split,
    manifest_content_sha256,
    manifest_sha256,
    parse_sample_id,
)  # fmt: skip

SUPERSET_ALGORITHM = "superset-v1"
SUPERSET_REPORT_VERSION = 1
FREE_CONFIG_KEYS = ("dataset_name", "num_poses")  # spec 029 C0 (c): may differ
SAME_KEYS = ("schema_version", "seed", "inputs", "skeleton", "cameras")  # must be equal


def pose_counts(manifest: dict) -> dict[int, int]:
    """Samples per pose index of a manifest."""
    out: dict[int, int] = {}
    for s in manifest["samples"]:
        p, _ = parse_sample_id(s["id"])
        out[p] = out.get(p, 0) + 1
    return out


def manifests_compatible(base: dict, other: dict) -> list[str]:
    """Why ``other`` would not render a pose as ``base`` does (spec 029 C0 (c)): ``config``
    must be equal except ``FREE_CONFIG_KEYS``, and every key in ``SAME_KEYS`` equal. Empty
    list: compatible."""
    errs = []
    bc = {k: v for k, v in base["config"].items() if k not in FREE_CONFIG_KEYS}
    oc = {k: v for k, v in other["config"].items() if k not in FREE_CONFIG_KEYS}
    for k in sorted(set(bc) | set(oc)):
        if bc.get(k) != oc.get(k):
            errs.append(f"config.{k} differs")
    for k in SAME_KEYS:
        if base.get(k) != other.get(k):
            errs.append(f"{k} differs")
    return errs


def extend_split(base_split: dict, manifest: dict) -> dict:
    """Superset split of ``manifest`` (spec 029 Q3, algorithm ``superset-v1``): the base
    split's val and test poses unchanged, train = the base train poses plus every pose of
    ``manifest`` that is in no base split. ``split_version`` 2; ``seed`` copied from the base
    (the seed of the base permutation); ``fractions`` the actual pose shares. Raises
    ``SplitError`` when a base pose is not in ``manifest`` or the manifest has no new pose."""
    counts = pose_counts(manifest)
    base = {k: [int(p) for p in base_split["poses"][k]] for k in SPLITS}
    base_all = {p for k in SPLITS for p in base[k]}
    missing = sorted(base_all - set(counts))
    if missing:
        raise SplitError(f"{len(missing)} base pose(s) not in the dataset, e.g. {missing[:5]}")
    new = sorted(set(counts) - base_all)
    if not new:
        raise SplitError("the dataset has no pose outside the base split")
    assigned = {"train": sorted(base["train"] + new), "val": sorted(base["val"]),
                "test": sorted(base["test"])}  # fmt: skip
    n = len(counts)
    return {
        "split_version": SPLIT_VERSION,
        "algorithm": SUPERSET_ALGORITHM,
        "unit": UNIT,
        "dataset_name": manifest["dataset_name"],
        "manifest_content_sha256": manifest_content_sha256(manifest),
        "manifest_code": dict(manifest["code"]),
        "seed": int(base_split["seed"]),
        "fractions": {k: len(assigned[k]) / n for k in SPLITS},
        "poses": assigned,
        "counts": {
            k: {"poses": len(v), "samples": sum(counts[p] for p in v)} for k, v in assigned.items()
        },  # fmt: skip
    }


def _describe(dataset_dir: Path | str, manifest: dict, split_path: Path | str) -> dict:
    return {
        "dataset_dir": str(dataset_dir),
        "dataset_name": manifest["dataset_name"],
        "manifest_content_sha256": manifest_content_sha256(manifest),
        "split_file": str(split_path),
        "split_sha256": sha256_file(Path(split_path)),
    }


def _samples_report(
    base_dir: Path, dataset_dir: Path, bm: dict, by_id: dict, poses: list[int], deep: bool,
    bck: dict, ck: dict,
) -> dict:  # fmt: skip
    """Counter of one split's base samples inside the larger dataset (spec 029 C0 (d))."""
    pose_set = set(poses)
    ids = [b for b in bm["samples"] if parse_sample_id(b["id"])[0] in pose_set]
    c = {"compared": len(ids), "present": 0, "labels_equal": 0, "image_equal": 0,
         "mask_equal": 0, "files_hashed": deep}  # fmt: skip
    for b in ids:
        o = by_id.get(b["id"])
        if o is None:
            continue
        c["present"] += 1
        labels = o["labels_sha256"] == b["labels_sha256"]
        if labels and deep:
            labels = sha256_file(dataset_dir / o["labels"]) == sha256_file(base_dir / b["labels"])
        c["labels_equal"] += labels
        for key, name in (("image", "image_equal"), ("mask", "mask_equal")):
            if deep:
                same = sha256_file(dataset_dir / o[key]) == sha256_file(base_dir / b[key])
            else:
                same = ck.get(o[key]) is not None and ck.get(o[key]) == bck.get(b[key])
            c[name] += same
    return c


def _full(c: dict) -> bool:
    return (
        c["compared"] == c["present"] == c["labels_equal"] == c["image_equal"] == c["mask_equal"]
        and c["compared"] > 0
    )


def superset_report(
    base_dir: Path | str, base_split_path: Path | str, dataset_dir: Path | str,
    split_path: Path | str,
) -> dict:  # fmt: skip
    """Rule C0 and the SUPERSET check of spec 029: is ``dataset_dir`` with ``split_path`` a
    superset of ``base_dir`` with ``base_split_path``, with the base samples byte-identical
    (val and test files hashed, train compared through ``checksums.json``)? Returns the
    report dict (``c0`` COMMON or NOT_COMMON, ``superset`` bool); never raises on a verdict."""
    base_dir, dataset_dir = Path(base_dir), Path(dataset_dir)
    bm, m = load_manifest(base_dir), load_manifest(dataset_dir)
    bs, s = load_split(base_split_path), load_split(split_path)
    bcounts, mcounts = pose_counts(bm), pose_counts(m)
    bsha, bcontent = manifest_sha256(base_dir), manifest_content_sha256(bm)
    sha, content = manifest_sha256(dataset_dir), manifest_content_sha256(m)
    split_problems = ["base: " + e for e in check_split_for(bs, bsha, bcontent, bcounts)] + [
        "extended: " + e for e in check_split_for(s, sha, content, mcounts)
    ]
    manifest_problems = manifests_compatible(bm, m)
    bp, mp = set(bcounts), set(mcounts)
    new = sorted(mp - bp)
    split_match = {
        "test": s["poses"]["test"] == bs["poses"]["test"],
        "val": s["poses"]["val"] == bs["poses"]["val"],
        "train": sorted(s["poses"]["train"]) == sorted(bs["poses"]["train"] + new),
        "base_poses_kept": bp <= mp,
        "new_poses": len(new),
        "new_first": new[0] if new else None,
        "new_last": new[-1] if new else None,
        "new_contiguous": new == list(range(new[0], new[-1] + 1)) if new else False,
    }
    by_id = {x["id"]: x for x in m["samples"]}
    bck = read_json(base_dir / "checksums.json")
    ck = read_json(dataset_dir / "checksums.json")
    samples = {
        name: _samples_report(
            base_dir, dataset_dir, bm, by_id, bs["poses"][name], name in ("val", "test"), bck, ck
        )
        for name in SPLITS
    }
    common_test = (
        not split_problems
        and not manifest_problems
        and split_match["test"]
        and split_match["val"]
        and split_match["train"]
        and split_match["base_poses_kept"]
        and _full(samples["test"])
        and _full(samples["val"])
    )
    superset = common_test and _full(samples["train"])
    return {
        "superset_report_version": SUPERSET_REPORT_VERSION,
        "base": _describe(base_dir, bm, base_split_path),
        "extended": _describe(dataset_dir, m, split_path),
        "manifest_problems": manifest_problems,
        "split_problems": split_problems,
        "split_match": split_match,
        "samples": samples,
        "common_test": common_test,
        "superset": superset,
        "c0": "COMMON" if common_test else "NOT_COMMON",
    }
