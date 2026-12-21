"""Fitted latent prior diagnostic (spec 027 FR-001..FR-007)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from strike_a_pose.data import PoseImageDataset
from strike_a_pose.eval import fitted_prior
from strike_a_pose.eval.cli import main
from strike_a_pose.eval.config import ConfigError
from strike_a_pose.eval.fitted_prior import (
    GMM,
    LABELS,
    Gaussian,
    beta_reading,
    copy_flag_count,
    copy_threshold,
    extend_record,
    fit_gaussian,
    fit_gmm,
    gmm_log_prob,
    harness_check,
    holes_verdict,
    kmeans_assign,
    latent_summary,
    readings,
    sample_gaussian,
    sample_gmm,
    score_full,
    set_order,
    train_pass,
)
from strike_a_pose.eval.fitted_prior_config import config_from_dict, load_config
from strike_a_pose.eval.sample import _train_arrays, nn_mse, score_set
from strike_a_pose.models import ConvAutoencoder

ROOT = Path(__file__).parents[1]
FIXTURE = "configs/fitted_prior_fixture.yaml"
CH = [16, 32, 64, 128, 256, 256]
SHA = {
    "beta0.1-seed0": "f87defef941ccc0e4f120a53b1c2c660613143df9b91880efbc8b3c81be9129f",
    "beta0.3": "225085998ab38582ecd882b4760f256b115a9941eedde4d199f79deb5726b0ee",
}


@pytest.fixture(autouse=True)
def _cwd(monkeypatch):
    monkeypatch.chdir(ROOT)


def _ckpt(path: Path, variational: bool, seed: int, latent_dim: int = 64) -> Path:
    torch.manual_seed(seed)
    m = ConvAutoencoder((256, 192), latent_dim, CH, variational=variational)
    torch.save({"model_hparams": m.hparams(), "model": m.state_dict()}, path)
    return path


def _cfg_file(tmp_path: Path, checkpoints: list[dict], **over) -> Path:
    d = load_config(FIXTURE).to_dict()
    d["checkpoints"] = checkpoints
    d.update(over)
    p = tmp_path / "fp.yaml"
    p.write_text(yaml.safe_dump(d))
    return p


def _sample_run(tmp_path: Path, vae: Path) -> Path:
    ae = _ckpt(tmp_path / "ae.pt", False, 1)
    root = tmp_path / "s"
    code = main(
        ["sample", "--config", "configs/sample_fixture.yaml", "--run-root", str(root),
         "--checkpoint", str(vae), "--reference-checkpoint", str(ae)]
    )  # fmt: skip
    assert code == 0
    (d,) = sorted(root.iterdir())
    return d


def _fp(tmp_path: Path, vae: Path, srun: Path, root_name: str = "fp", *extra: str, **over):
    cfg = _cfg_file(
        tmp_path,
        [{"name": "vae-fixture", "checkpoint": str(vae), "expected_sample_run": str(srun)}],
        **over,
    )
    root = tmp_path / root_name
    code = main(["fitted-prior", "--config", str(cfg), "--run-root", str(root), *extra])
    return code, (sorted(root.iterdir()) if root.exists() else [])


def _two_clusters(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.tensor([-5.0, 0.0]) + 0.5 * torch.randn(400, 2, generator=g, dtype=torch.float64)
    b = torch.tensor([5.0, 0.0]) + 0.5 * torch.randn(400, 2, generator=g, dtype=torch.float64)
    return torch.cat([a, b])


def test_fit_gaussian_full_and_diag():
    g = torch.Generator().manual_seed(0)
    cov = torch.tensor([[1.0, 0.9], [0.9, 1.0]], dtype=torch.float64)
    x = (
        torch.tensor([3.0, -1.0], dtype=torch.float64)
        + torch.randn(20000, 2, generator=g, dtype=torch.float64) @ torch.linalg.cholesky(cov).T
    )
    full = fit_gaussian(x, 1e-9)
    assert full.mean.dtype == full.chol.dtype == torch.float64
    assert torch.allclose(full.mean, torch.tensor([3.0, -1.0], dtype=torch.float64), atol=0.05)
    assert torch.allclose(full.chol @ full.chol.T, cov, atol=0.05)
    diag = fit_gaussian(x, 1e-9, diagonal=True)
    assert diag.chol[0, 1] == 0 and diag.chol[1, 0] == 0
    cf = full.chol @ full.chol.T
    assert torch.allclose(torch.diagonal(diag.chol) ** 2, torch.diagonal(cf), rtol=1e-9, atol=0)
    z = fit_gaussian(torch.zeros(5, 3), reg=0.25)
    assert torch.equal(z.chol, 0.5 * torch.eye(3, dtype=torch.float64))


def test_fit_gaussian_extra_var():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(200, 2, generator=g) @ torch.tensor([[1.0, 0.0], [0.5, 2.0]])
    ev = torch.tensor([0.5, 2.0])
    a, b = fit_gaussian(x, 1e-4), fit_gaussian(x, 1e-4, extra_var=ev)
    diff = b.chol @ b.chol.T - a.chol @ a.chol.T
    assert torch.allclose(diff, torch.diag(ev.double()), atol=1e-10)


def test_sample_gaussian_affine():
    g = Gaussian(
        torch.tensor([1.0, -2.0], dtype=torch.float64),
        torch.tensor([[2.0, 0.0], [0.5, 1.0]], dtype=torch.float64),
    )
    eps = torch.randn(10, 2, generator=torch.Generator().manual_seed(0))
    z = sample_gaussian(g, eps)
    assert torch.equal(z, (g.mean + eps.double() @ g.chol.T).float())
    assert z.dtype == torch.float32


@pytest.mark.parametrize("seed", range(5))
def test_em_recovers_two_clusters(seed):
    gmm = fit_gmm(_two_clusters(), 2, seed, 1e-6, 100, 1e-6)
    order = torch.argsort(gmm.means[:, 0])
    means, w = gmm.means[order], gmm.weights[order]
    truth = torch.tensor([[-5.0, 0.0], [5.0, 0.0]], dtype=torch.float64)
    assert torch.allclose(means, truth, atol=0.15)
    assert torch.allclose(w, torch.tensor([0.5, 0.5], dtype=torch.float64), atol=0.02)
    for k in range(2):
        c = gmm.chols[order][k]
        assert torch.allclose(c @ c.T, 0.25 * torch.eye(2, dtype=torch.float64), atol=0.06)
    assert gmm.converged


def test_em_deterministic_under_seed():
    x = _two_clusters()
    a, b = fit_gmm(x, 2, 3, 1e-6, 100, 1e-6), fit_gmm(x, 2, 3, 1e-6, 100, 1e-6)
    assert torch.equal(a.weights, b.weights)
    assert torch.equal(a.means, b.means)
    assert torch.equal(a.chols, b.chols)
    assert a.mean_log_likelihood == b.mean_log_likelihood


def test_em_log_likelihood_nondecreasing():
    gmm = fit_gmm(_two_clusters(), 2, 0, 1e-6, 15, 0.0)
    ll = gmm.mean_log_likelihood
    assert all(b >= a - 1e-9 for a, b in zip(ll, ll[1:], strict=False))
    assert gmm.n_iter == 15 and not gmm.converged


def test_fit_gmm_rejects_bad_k():
    x = torch.randn(10, 2)
    for k in (0, 11):
        with pytest.raises(ValueError):
            fit_gmm(x, k, 0, 1e-6, 10, 1e-3)


def test_gmm_log_prob_matches_torch():
    x = torch.randn(300, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    x = x @ torch.tensor([[1.0, 0.0, 0.0], [0.3, 2.0, 0.0], [0.1, 0.2, 0.5]], dtype=torch.float64)
    g = fit_gaussian(x, 1e-6)
    lp = gmm_log_prob(x, torch.ones(1, dtype=torch.float64), g.mean[None], g.chol[None])
    want = torch.distributions.MultivariateNormal(g.mean, scale_tril=g.chol).log_prob(x)
    assert lp.shape == (300, 1)
    assert torch.allclose(lp[:, 0], want, atol=1e-10)


def test_sample_gmm():
    gmm = GMM(
        weights=torch.tensor([0.25, 0.75], dtype=torch.float64),
        means=torch.tensor([[-10.0, 0.0], [10.0, 0.0]], dtype=torch.float64),
        chols=torch.eye(2, dtype=torch.float64).repeat(2, 1, 1),
        mean_log_likelihood=(),
        converged=True,
    )
    eps = torch.randn(4000, 2, generator=torch.Generator().manual_seed(0))
    z, comp = sample_gmm(gmm, eps, 7)
    assert z.dtype == torch.float32 and z.shape == (4000, 2)
    assert abs(float((comp == 1).double().mean()) - 0.75) < 0.03
    want = gmm.means[comp] + eps.double()
    assert torch.allclose(z.double(), want, atol=1e-5)
    assert torch.equal(sample_gmm(gmm, eps, 7)[1], comp)


def test_kmeans_assign_deterministic():
    x = _two_clusters()
    a, b = kmeans_assign(x, 3, 5), kmeans_assign(x, 3, 5)
    assert torch.equal(a, b)
    assert a.shape == (800,) and int(a.min()) >= 0 and int(a.max()) < 3


def test_score_full_matches_score_set():
    g = torch.Generator().manual_seed(0)
    imgs = torch.rand(6, 64, generator=g) * 0.4
    imgs[0] = 0.0
    imgs[1].reshape(8, 8)[2:6, 2:6] = 0.9
    imgs[2].reshape(8, 8)[1:5, 1:5] = 0.9
    imgs[3].reshape(8, 8)[0:2, 0:2] = 0.9
    imgs[3].reshape(8, 8)[5:8, 5:8] = 0.9
    imgs[4].reshape(8, 8)[1:7, 1:7] = 0.9
    train = torch.randint(0, 256, (10, 64), generator=g, dtype=torch.uint8)
    rec, idx, mse = score_full(imgs, train, 5.0, 40.0, 0.5, (8, 8))
    rec2, idx2 = score_set(imgs, train, 5.0, 40.0, 0.5, (8, 8))
    assert rec == rec2
    assert torch.equal(idx, idx2)
    assert torch.equal(mse, nn_mse(imgs, train)[1])
    assert mse.dtype == torch.float64 and mse.shape == (6,)


def test_copy_rules():
    assert copy_threshold(torch.arange(101.0), 0.05) == 5.0
    assert copy_flag_count(1024, 0.05, 2.0) == 103
    assert copy_flag_count(8, 0.05, 2.0) == 1
    rec = {
        "n": 4, "fail_empty": 0, "fail_area": 1, "fail_components": 0,
        "valid_fraction": 0.75,
    }  # fmt: skip
    mse = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    idx = torch.tensor([3, 3, 1, 2])
    out = extend_record(rec, idx, mse, 0.25, 2)
    assert out["valid"] == 3 and out["copy_count"] == 2
    assert out["copying"] is True and out["unique_nn"] == 3
    assert out["fail_area"] == 1 and out["nn_mse_p05"] == pytest.approx(0.115)


def _expected() -> dict:
    return {
        "checkpoint": {"path": "x.pt", "sha256": "ab"},
        "criteria": {"area_bounds_px": [2642.0, 4662.0]},
        "sets": {
            "vae_prior": {
                "n": 1024, "valid_fraction": 0.206055, "fail_empty": 0, "fail_area": 214,
                "fail_components": 599, "foreground_px_mean": 3470.01,
            },
            "vae_recon_val": {
                "n": 1024, "valid_fraction": 0.774414, "fail_empty": 0, "fail_area": 231,
                "fail_components": 0, "foreground_px_mean": 4256.72,
            },
        },
    }  # fmt: skip


def _got() -> dict:
    return {
        "prior": {
            "n": 1024, "valid": 211, "fail_empty": 0, "fail_area": 214, "fail_components": 599,
            "foreground_px_mean": 3470.0123,
        },
        "recon_val": {
            "n": 1024, "valid": 793, "fail_empty": 0, "fail_area": 231, "fail_components": 0,
            "foreground_px_mean": 4256.7201,
        },
    }  # fmt: skip


def test_harness_check():
    exp, bounds = _expected(), [2642.0, 4662.0]
    ok = harness_check(_got(), exp, "ab", bounds)
    assert ok["pass"] is True and ok["mismatches"] == []
    assert ok["expected_valid"] == {"prior": 211, "recon_val": 793}
    cases = []
    g = _got()
    g["prior"]["fail_area"] = 215
    cases.append((g, exp, "ab", bounds, "prior.fail_area"))
    g = _got()
    g["prior"]["valid"] = 212
    cases.append((g, exp, "ab", bounds, "prior.valid"))
    g = _got()
    g["recon_val"]["foreground_px_mean"] = 4256.9
    cases.append((g, exp, "ab", bounds, "recon_val.foreground_px_mean"))
    cases.append((_got(), exp, "ab", [2642.0, 4663.0], "area_bounds_px"))
    cases.append((_got(), exp, "cd", bounds, "checkpoint.sha256"))
    for got, e, sha, b, key in cases:
        r = harness_check(got, e, sha, b)
        assert r["pass"] is False
        assert len(r["mismatches"]) == 1 and r["mismatches"][0].startswith(key), (key, r)


FITTED = ("diag", "full", "full_agg", "gmm10", "gmm50")


def _verdict(n0, gmm50, copying=(), guard_valid=True, **over):
    counts = dict.fromkeys(FITTED, 200) | {"gmm50": gmm50} | over
    cp = {s: s in copying for s in FITTED}
    return holes_verdict(n0, counts, cp, FITTED, 1024, guard_valid)


def test_holes_verdict_boundaries():
    for n0, edges in ((211, (251, 252, 290, 291)), (375, (415, 416, 454, 455))):
        got = [_verdict(n0, c)["label"] for c in edges]
        assert got == ["NOT CONFIRMED", "WEAK", "WEAK", "CONFIRMED"], (n0, got)
    v = _verdict(211, 291)
    assert v["best"] == "gmm50" and v["gain"] == 80 and v["test"] == "HELPS"
    assert v["best_count"] == 291 and v["n0"] == 211
    v = _verdict(211, 400, copying=("gmm50",))
    assert v["best"] != "gmm50" and v["label"] == "NOT CONFIRMED"
    v = _verdict(211, 400, copying=FITTED)
    assert v["label"] == "NO ELIGIBLE SAMPLER" and v["best"] is None and v["candidates"] == []
    v = _verdict(211, 400, copying=("gmm50",), guard_valid=False)
    assert v["label"] == "CONFIRMED (copy guard void)" and v["best"] == "gmm50"
    v = _verdict(211, 100, diag=300, full=300)
    assert v["best"] == "diag"
    assert {v["label"]} <= set(LABELS)


def _counts(**over):
    base = {
        "diag": 200, "full": 200, "full_agg": 200, "gmm10": 200, "gmm50": 200,
        "prior_t0.85": 200, "prior_t0.7": 200, "recon_train": 700,
    }  # fmt: skip
    return base | over


def _read(n0=200, best=None, **over):
    c = _counts(**over)
    best = (
        max(c[s] for s in ("diag", "full", "full_agg", "gmm10", "gmm50")) if best is None else best
    )
    return readings(n0, c, ("gmm10", "gmm50"), ("prior_t0.85", "prior_t0.7"), best, 1024)


def test_readings_and_beta():
    assert _read(full=300)["R2a_shape"] == "correlations help"
    assert _read(diag=300)["R2a_shape"] == "correlations hurt"
    assert _read(full=239)["R2a_shape"] == "no clear difference"
    assert _read(full_agg=300)["R2b_width"] == "posterior width helps"
    assert _read(full=300)["R2b_width"] == "posterior width hurts"
    assert _read(gmm50=300)["R2c_modes"] == "modes help"
    assert _read(full=300, gmm10=100, gmm50=100)["R2c_modes"] == "modes hurt"
    assert _read(gmm10=239)["R2c_modes"] == "no clear difference"
    assert _read(**{"prior_t0.7": 280})["R2d_shrinkage"] == "shrinking N(0, I) closes the gap"
    assert _read(**{"prior_t0.7": 240})["R2d_shrinkage"] == "shrinking does not help"
    assert _read(**{"prior_t0.85": 250})["R2d_shrinkage"] == "weak"
    r = _read(n0=200, best=350)
    assert r["R2e_gap_closed"] == pytest.approx((350 - 200) / (700 - 200))
    assert _read(n0=700, best=350)["R2e_gap_closed"] is None
    assert _read(n0=200, best=None, recon_train=200)["R2e_gap_closed"] is None
    assert beta_reading(100, 60) == "higher β leaves less to gain"
    assert beta_reading(60, 100) == "higher β leaves more to gain"
    assert beta_reading(100, 61) == "no clear difference"
    assert beta_reading(None, 3) is None


def test_latent_summary():
    mu = torch.tensor([[1.0, -2.0], [1.0, 2.0], [1.0, -2.0], [1.0, 2.0]])
    s = latent_summary(mu, torch.zeros(4, 2))
    assert s["sigma2_mean"] == 1.0
    assert s["active_dims"] == 1
    assert s["mu_var_max"] == 4.0
    assert s["dim"] == 2 and s["mu_var_mean"] == 2.0


def test_train_pass_matches_sample_arrays(tmp_path):
    ds = PoseImageDataset("tests/fixtures/smpl_fixture", split="train",
                          split_file="splits/smpl_fixture.json")  # fmt: skip
    torch.manual_seed(0)
    model = ConvAutoencoder((256, 192), 64, CH, variational=True)
    model.eval()
    u8, areas, enc = train_pass(ds, [model], 4)
    u8_ref, areas_ref = _train_arrays(ds, 4)
    assert torch.equal(u8, u8_ref) and torch.equal(areas, areas_ref)
    with torch.no_grad():
        mu = torch.cat(
            [model.encode(b["image"]) for b in DataLoader(ds, batch_size=4, shuffle=False)]
        )
    assert len(enc) == 1 and enc[0][0].dtype == torch.float32
    assert torch.equal(enc[0][0], mu)
    assert enc[0][1].shape == mu.shape


def test_config_validation():
    base = load_config(FIXTURE).to_dict()
    cfg = config_from_dict(base)
    assert config_from_dict(cfg.to_dict()) == cfg
    assert cfg.with_overrides(threads=3).threads == 3
    ck = base["checkpoints"][0]
    bad = [
        {"bogus": 1},
        {"checkpoints": []},
        {"checkpoints": [ck, dict(ck)]},
        {"checkpoints": [{"name": "a", "checkpoint": "x"}]},
        {"temperatures": [1.0]},
        {"temperatures": [0.7, 0.7]},
        {"gmm_components": [0]},
        {"heldout_split": "train"},
        {"threads": 0},
        {"copy_quantile": 0.6},
        {"reg_covar": 0},
        {"n_samples": True},
    ]
    for over in bad:
        with pytest.raises(ConfigError):
            config_from_dict(base | over)


def test_real_config_027():
    cfg = load_config("configs/smpl_proc_v3/fitted_prior_027.yaml")
    assert tuple(c.name for c in cfg.checkpoints) == ("beta0.1-seed0", "beta0.3")
    assert cfg.temperatures == (0.85, 0.7) and cfg.gmm_components == (10, 50)
    assert (cfg.sampling_seed, cfg.em_seed, cfg.n_samples, cfg.n_recon) == (0, 0, 1024, 1024)
    assert cfg.batch_size == 256 and cfg.threads == 2 and cfg.heldout_split == "val"
    assert cfg.iou_threshold == 0.075 and cfg.reg_covar == 1e-4 and cfg.em_tol == 1e-3
    assert cfg.em_max_iter == 100 and cfg.copy_quantile == 0.05 and cfg.copy_factor == 2.0
    assert cfg.mem_limit_mb == 8000 and cfg.min_available_mb == 7000
    assert cfg.dataset_dir == "/home/user/strike-a-pose/data/generated/smpl_proc_v3"
    assert cfg.split_file == "splits/smpl_proc_v3.json"
    for spec, n0 in zip(cfg.checkpoints, (211, 375), strict=True):
        run = Path(spec.expected_sample_run)
        assert run.is_dir()
        rec = json.loads((run / "samples.json").read_text())
        assert rec["checkpoint"]["sha256"] == SHA[spec.name]
        assert spec.checkpoint.endswith(rec["checkpoint"]["path"])
        p = rec["sets"]["vae_prior"]
        assert round(p["valid_fraction"] * p["n"]) == n0
        c = yaml.safe_load((run / "config.yaml").read_text())
        assert c["seed"] == 0 and c["n_samples"] == 1024 and c["n_recon"] == 1024
        assert c["batch_size"] == 256 and c["recon_split"] == "val"
        assert c["iou_threshold"] == 0.075


def test_fixture_end_to_end(tmp_path):
    vae = _ckpt(tmp_path / "vae.pt", True, 0)
    srun = _sample_run(tmp_path, vae)
    threads = torch.get_num_threads()
    code, dirs = _fp(tmp_path, vae, srun)
    assert code == 0 and len(dirs) == 1
    assert torch.get_num_threads() == threads
    d = dirs[0]
    assert {p.name for p in d.iterdir()} == {
        "config.yaml", "fitted_prior.json", "run_info.json", "samples_vae-fixture.png",
    }  # fmt: skip
    rec = json.loads((d / "fitted_prior.json").read_text())
    assert rec["complete"] is True
    cp = rec["checkpoints"]["vae-fixture"]
    assert cp["harness"]["pass"] is True
    cfg = load_config(FIXTURE)
    assert set(cp["sets"]) == {*set_order(cfg), "real_heldout"}  # json keys are sorted
    for name, s in cp["sets"].items():
        assert s["valid"] + s["fail_empty"] + s["fail_area"] + s["fail_components"] == s["n"]
        want = 4 if name in ("recon_val", "real_heldout") else 8
        assert s["n"] == want, name
    assert cp["verdict"]["label"] in LABELS
    assert cp["fits"]["gmm2"]["n_iter"] >= 1
    info = json.loads((d / "run_info.json").read_text())
    assert info["status"] == "complete"
    code, dirs2 = _fp(tmp_path, vae, srun, "fp2")
    assert code == 0 and len(dirs2) == 1
    rec2 = json.loads((dirs2[0] / "fitted_prior.json").read_text())
    cp2 = rec2["checkpoints"]["vae-fixture"]
    assert cp2["sets"] == cp["sets"]
    strip = lambda f: {k: {a: b for a, b in v.items() if a != "fit_s"} for k, v in f.items()}  # noqa: E731
    assert strip(cp2["fits"]) == strip(cp["fits"])


def test_harness_mismatch_stops(tmp_path):
    vae = _ckpt(tmp_path / "vae.pt", True, 0)
    good = _sample_run(tmp_path, vae)
    bad = tmp_path / "bad"
    shutil.copytree(good, bad)
    r = json.loads((bad / "samples.json").read_text())
    r["sets"]["vae_prior"]["fail_area"] += 1
    (bad / "samples.json").write_text(json.dumps(r))
    code, dirs = _fp(tmp_path, vae, bad)
    assert code == 3 and len(dirs) == 1
    rec = json.loads((dirs[0] / "fitted_prior.json").read_text())
    cp = rec["checkpoints"]["vae-fixture"]
    assert cp["harness"]["pass"] is False
    assert any(m.startswith("prior.fail_area") for m in cp["harness"]["mismatches"])
    assert set(cp["sets"]) == {"prior", "recon_val"}
    info = json.loads((dirs[0] / "run_info.json").read_text())
    assert info["status"] == "harness_mismatch"


def test_refusals(tmp_path, monkeypatch):
    vae = _ckpt(tmp_path / "vae.pt", True, 0)
    srun = _sample_run(tmp_path, vae)
    other = _ckpt(tmp_path / "other.pt", True, 5)
    (tmp_path / "o").mkdir()
    orun = _sample_run(tmp_path / "o", other)
    code, dirs = _fp(tmp_path, vae, orun, "r1")
    assert code == 2 and dirs == []
    ae = _ckpt(tmp_path / "plain.pt", False, 2)
    code, dirs = _fp(tmp_path, ae, srun, "r2")
    assert code == 2 and dirs == []
    code, dirs = _fp(tmp_path, vae, srun, "r3", "--only", "nosuch")
    assert code == 2 and dirs == []
    monkeypatch.setattr(fitted_prior, "available_mb", lambda: 10.0)
    code, dirs = _fp(tmp_path, vae, srun, "r4", min_available_mb=7000)
    assert code == 5 and dirs == []


def test_memory_guard_partial_record(tmp_path, monkeypatch):
    vae = _ckpt(tmp_path / "vae.pt", True, 0)
    srun = _sample_run(tmp_path, vae)
    monkeypatch.setattr(fitted_prior, "peak_rss_mb", lambda: 1e9)
    code, dirs = _fp(tmp_path, vae, srun)
    assert code == 5 and len(dirs) == 1
    info = json.loads((dirs[0] / "run_info.json").read_text())
    assert info["status"] == "memory_guard"
    rec = json.loads((dirs[0] / "fitted_prior.json").read_text())
    assert rec["complete"] is False


def test_training_code_untouched():
    # Base is the slice 026 block-B commit: after the 026 merge the training code differs
    # from c5d962c by 026's keys only (026 rule R0 reproduced the recorded run exactly).
    ok = subprocess.run(["git", "rev-parse", "--verify", "d16a744^{commit}"], capture_output=True)
    if ok.returncode != 0:
        pytest.skip("commit d16a744 not available")
    r = subprocess.run(
        ["git", "diff", "--quiet", "d16a744", "--", "src/strike_a_pose/train/__init__.py",
         "src/strike_a_pose/train/cli.py", "src/strike_a_pose/train/guards.py",
         "src/strike_a_pose/train/objective.py", "uv.lock", "pyproject.toml"],
    )  # fmt: skip  # spec 031: config.py, trainer.py, disk_images.py may change
    assert r.returncode == 0
