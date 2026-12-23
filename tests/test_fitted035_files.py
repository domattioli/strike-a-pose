"""Files of spec 035: the config differs from slice 027's only where the spec says so."""

import json
from dataclasses import replace
from pathlib import Path

from strike_a_pose.eval.fitted_prior_config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _cfg(name):
    return load_config(str(ROOT / "configs/smpl_proc_v3" / name))


def test_config_035_equals_027_settings():
    old, new = _cfg("fitted_prior_027.yaml"), _cfg("fitted_prior_035.yaml")
    assert new.dataset_dir == "data/generated/smpl_proc_v3"
    same = replace(
        old,
        run_name="fitted-prior-035-on-v3",
        dataset_dir=new.dataset_dir,
        checkpoints=new.checkpoints,
    )
    assert new == same


def test_expected_records_035():
    cfg = _cfg("fitted_prior_035.yaml")
    counts = {}
    for c in cfg.checkpoints:
        rec = json.loads((ROOT / c.expected_sample_run / "samples.json").read_text())
        assert Path(c.checkpoint).parent.name in rec["checkpoint"]["path"]
        counts[c.name] = round(rec["sets"]["vae_prior"]["valid_fraction"] * 1024)
    assert counts == {"K48v5": 341, "K48b2": 421}
