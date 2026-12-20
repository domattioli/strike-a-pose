"""Fitted latent prior diagnostic (spec 027 FR-001..FR-007).

Fit densities to a VAE's train-set posterior means (diagonal and full Gaussians, a Gaussian
with the mean posterior variance added, Gaussian mixtures by EM), decode samples of them and of
the standard prior N(0, I), score every set with the sample-run criteria, and apply the
pre-registered rules R1-R3 (spec 027) mechanically. Descriptive only: the 021 goal stays closed.
"""

import json
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from strike_a_pose.data import DatasetError, PoseImageDataset
from strike_a_pose.datagen.assets import sha256_file
from strike_a_pose.models import ConvAutoencoder
from strike_a_pose.runlog import (
    checksums_sha256,
    environment_summary,
    git_info,
    make_run_dir,
    peak_rss_mb,
    round_sig,
    seed_everything,
    utc_now,
    write_json_exact,
    write_yaml,
)

from .config import ConfigError
from .fitted_prior_config import FittedPriorConfig
from .generative import GenEntry, compare_prior
from .report import grid_figure
from .sample import (
    AREA_PERCENTILES,
    LARGEST_FRACTION,
    NN_CHUNK,
    _load,
    _val_images,
    classify,
    decode_batches,
    nn_mse,
)

FITTED_VERSION = 1
CONFIRM_GAIN = 80  # counts: two training-seed ranges (spec 027 R1)
NOT_CONFIRMED_GAIN = 40  # counts: one training-seed range (slice 024)
CLEAR_DIFF = 40  # counts: R2 / R3 "clear" difference
GMM_SEED_OFFSET = 1  # component draws: Generator().manual_seed(sampling_seed + 1)
PICK_SEED_OFFSET = 2  # train images of agg_post / recon_train: seed sampling_seed + 2
KMEANS_ITERS = 10
ACTIVE_VAR = 0.01  # a latent dimension is "active" when var(mu) > 0.01
HARNESS_PAIRS = (("prior", "vae_prior"), ("recon_val", "vae_recon_val"))
HARNESS_INT_KEYS = ("n", "fail_empty", "fail_area", "fail_components")
LABELS = (
    "CONFIRMED",
    "CONFIRMED (copy guard void)",
    "WEAK",
    "NOT CONFIRMED",
    "NO ELIGIBLE SAMPLER",
)


class HarnessError(RuntimeError):
    """The re-scored prior / recon_val sets differ from the committed sample run (spec 027)."""


class MemoryGuardError(RuntimeError):
    """Available memory too low at start, or peak RSS above the limit during the run."""


def temp_name(t: float) -> str:
    return f"prior_t{t:g}"  # 0.85 -> "prior_t0.85"


def fitted_names(cfg: FittedPriorConfig) -> tuple[str, ...]:
    return ("diag", "full", "full_agg", *(f"gmm{k}" for k in cfg.gmm_components))


def set_order(cfg: FittedPriorConfig) -> tuple[str, ...]:
    return (
        "prior",
        *(temp_name(t) for t in cfg.temperatures),
        *fitted_names(cfg),
        "agg_post",
        "recon_train",
        "recon_val",
    )


# --- Gaussian fits -----------------------------------------------------------------------


@dataclass(frozen=True)
class Gaussian:
    mean: torch.Tensor  # [d] float64
    chol: torch.Tensor  # [d, d] float64, lower triangular (diagonal for diag fits)


def fit_gaussian(
    x: torch.Tensor, reg: float, diagonal: bool = False, extra_var: torch.Tensor | None = None
) -> Gaussian:
    """Mean and Cholesky factor of the population covariance of ``x`` [N, d] (spec 027)."""
    x = x.double()
    n, d = x.shape
    mean = x.mean(0)
    xc = x - mean
    cov = xc.T @ xc / n
    if extra_var is not None:
        cov = cov + torch.diag(extra_var.double())
    if diagonal:
        cov = torch.diag(torch.diagonal(cov))
    cov = cov + reg * torch.eye(d, dtype=torch.float64)
    return Gaussian(mean, torch.linalg.cholesky(cov))


def sample_gaussian(g: Gaussian, eps: torch.Tensor) -> torch.Tensor:
    return (g.mean + eps.double() @ g.chol.T).float()


# --- GMM (torch EM, float64) -------------------------------------------------------------


@dataclass(frozen=True)
class GMM:
    weights: torch.Tensor  # [K] float64
    means: torch.Tensor  # [K, d]
    chols: torch.Tensor  # [K, d, d] lower triangular
    mean_log_likelihood: tuple[float, ...]  # one per E-step, nats per point
    converged: bool

    @property
    def n_iter(self) -> int:
        return len(self.mean_log_likelihood)


def sq_dist(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Squared distances [N, K] between rows of ``x`` and ``c``."""
    return ((x * x).sum(1, keepdim=True) + (c * c).sum(1)[None] - 2 * x @ c.T).clamp_min(0)


def kmeans_assign(x: torch.Tensor, k: int, seed: int, iters: int = KMEANS_ITERS) -> torch.Tensor:
    """k-means++ initialisation and ``iters`` Lloyd steps; labels [N] int64."""
    n = x.shape[0]
    g = torch.Generator().manual_seed(seed)
    first = int(torch.randint(n, (1,), generator=g))
    picked = [first]
    d2 = sq_dist(x, x[[first]])[:, 0]
    for _ in range(k - 1):
        p = d2 if float(d2.sum()) > 0 else torch.ones_like(d2)
        j = int(torch.multinomial(p, 1, generator=g))
        picked.append(j)
        d2 = torch.minimum(d2, sq_dist(x, x[[j]])[:, 0])
    c = x[picked].clone()
    for _ in range(iters):
        a = sq_dist(x, c).argmin(1)
        for i in range(k):
            m = a == i
            if bool(m.any()):
                c[i] = x[m].mean(0)
    return sq_dist(x, c).argmin(1)


def gmm_log_prob(
    x: torch.Tensor, weights: torch.Tensor, means: torch.Tensor, chols: torch.Tensor
) -> torch.Tensor:
    """``log(w_k N(x | mu_k, L_k L_k^T))`` as [N, K]."""
    n, d = x.shape
    out = torch.empty(n, weights.shape[0], dtype=x.dtype)
    for k in range(weights.shape[0]):
        sol = torch.linalg.solve_triangular(chols[k], (x - means[k]).T, upper=False)
        logdet = 2 * torch.log(torch.diagonal(chols[k])).sum()
        out[:, k] = torch.log(weights[k]) - 0.5 * (
            d * math.log(2 * math.pi) + logdet + (sol * sol).sum(0)
        )
    return out


def fit_gmm(x: torch.Tensor, k: int, seed: int, reg: float, max_iter: int, tol: float) -> GMM:
    """EM for a K-component full-covariance mixture; k-means++ / Lloyd initialisation."""
    n, d = x.shape
    if not 1 <= k <= n:
        raise ValueError(f"k must be in 1..{n}, got {k}")
    x = x.double()
    eye = torch.eye(d, dtype=torch.float64)
    r = torch.nn.functional.one_hot(kmeans_assign(x, k, seed), k).double()

    def m_step(r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nk = r.sum(0) + 10 * torch.finfo(torch.float64).eps
        weights = nk / n
        means = (r.T @ x) / nk[:, None]
        chols = torch.empty(k, d, d, dtype=torch.float64)
        for i in range(k):
            dk = x - means[i]
            chols[i] = torch.linalg.cholesky((r[:, i, None] * dk).T @ dk / nk[i] + reg * eye)
        return weights, means, chols

    weights, means, chols = m_step(r)
    hist: list[float] = []
    converged = False
    for it in range(max_iter):
        lp = gmm_log_prob(x, weights, means, chols)
        ll = torch.logsumexp(lp, 1)
        hist.append(float(ll.mean()))
        r = torch.exp(lp - ll[:, None])
        weights, means, chols = m_step(r)
        if it >= 1 and abs(hist[-1] - hist[-2]) < tol:
            converged = True
            break
    return GMM(weights, means, chols, tuple(hist), converged)


def sample_gmm(gmm: GMM, eps: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(z float32 [n, d], component int64 [n])`` for standard-normal ``eps`` [n, d]."""
    g = torch.Generator().manual_seed(seed)
    comp = torch.multinomial(gmm.weights, eps.shape[0], replacement=True, generator=g)
    z = gmm.means[comp] + torch.einsum("nij,nj->ni", gmm.chols[comp], eps.double())
    return z.float(), comp


# --- Scoring, copy guard, harness --------------------------------------------------------


def score_full(
    images: torch.Tensor, train_u8: torch.Tensor, lo: float, hi: float, threshold: float,
    image_size: tuple[int, int], chunk: int = NN_CHUNK,
) -> tuple[dict, torch.Tensor, torch.Tensor]:  # fmt: skip
    """``sample.score_set`` plus the per-sample NN MSE: ``(record, nn idx, nn mse [n])``."""
    n = images.shape[0]
    h, w = image_size
    fails = {"empty": 0, "area": 0, "components": 0}
    fg = (images > threshold).reshape(n, h, w).numpy()
    for k in range(n):
        c = classify(fg[k], lo, hi)
        if c != "valid":
            fails[c] += 1
    idx, mse = nn_mse(images, train_u8, chunk=chunk)
    valid = n - sum(fails.values())
    rec = {
        "n": n,
        "valid_fraction": valid / n if n else 0.0,
        "fail_empty": fails["empty"],
        "fail_area": fails["area"],
        "fail_components": fails["components"],
        "nn_mse_mean": float(mse.mean()) if n else None,
        "nn_mse_median": float(mse.median()) if n else None,
        "foreground_px_mean": float(fg.reshape(n, -1).sum(1).mean()) if n else None,
    }
    return rec, idx, mse


def copy_threshold(ref_mse: torch.Tensor, q: float) -> float:
    return float(torch.quantile(ref_mse.double(), q))


def copy_flag_count(n: int, q: float, factor: float) -> int:
    return math.ceil(factor * q * n)


def extend_record(
    rec: dict, idx: torch.Tensor, mse: torch.Tensor, threshold: float, flag_n: int
) -> dict:
    """``rec`` plus ``valid``, ``copy_count``, ``copying``, ``nn_mse_p05``, ``unique_nn``."""
    n = rec["n"]
    copy_count = int((mse < threshold).sum())
    return rec | {
        "valid": n - rec["fail_empty"] - rec["fail_area"] - rec["fail_components"],
        "copy_count": copy_count,
        "copying": copy_count >= flag_n,
        "nn_mse_p05": float(torch.quantile(mse.double(), 0.05)) if n else None,
        "unique_nn": int(idx.unique().numel()) if n else 0,
    }


def harness_check(got: dict, expected: dict, sha256: str, area_bounds: list[float]) -> dict:
    """Compare our ``prior`` / ``recon_val`` records with the committed sample run."""
    mismatches: list[str] = []
    expected_valid: dict[str, int] = {}
    rel: dict[str, float] = {}
    for ours, theirs in HARNESS_PAIRS:
        g, e = got[ours], expected["sets"][theirs]
        for key in HARNESS_INT_KEYS:
            if g[key] != e[key]:
                mismatches.append(f"{ours}.{key}: {g[key]} != {e[key]}")
        ev = round(e["valid_fraction"] * e["n"])
        expected_valid[ours] = ev
        if g["valid"] != ev:
            mismatches.append(f"{ours}.valid: {g['valid']} != {ev}")
        fg = round_sig(g["foreground_px_mean"])
        if fg != e["foreground_px_mean"]:
            mismatches.append(f"{ours}.foreground_px_mean: {fg} != {e['foreground_px_mean']}")
        gm, em = g.get("nn_mse_mean"), e.get("nn_mse_mean")
        if gm is not None and em:
            rel[ours] = abs(gm - em) / em
    if list(area_bounds) != expected["criteria"]["area_bounds_px"]:
        mismatches.append(
            f"area_bounds_px: {list(area_bounds)} != {expected['criteria']['area_bounds_px']}"
        )
    if sha256 != expected["checkpoint"]["sha256"]:
        mismatches.append(f"checkpoint.sha256: {sha256} != {expected['checkpoint']['sha256']}")
    return {
        "pass": not mismatches,
        "mismatches": mismatches,
        "expected_valid": expected_valid,
        "nn_mse_mean_rel_diff": rel,
    }


# --- Rules (spec 027 R1-R3) --------------------------------------------------------------


def two_sd(a: int, b: int, n: int) -> str:
    """Two-proportion test (spec 021 Q9) of ``a / n`` against ``b / n``: HELPS / HURTS / ..."""
    return compare_prior(
        GenEntry("a", {}, {}, a / n, n, None, None), GenEntry("b", {}, {}, b / n, n, None, None)
    )[0]


def holes_verdict(
    n0: int, counts: dict, copying: dict, fitted: tuple[str, ...], n: int, guard_valid: bool
) -> dict:
    """R1: do the fitted samplers close holes of the standard prior (counts, spec 027)."""
    cand = [s for s in fitted if not copying[s]] if guard_valid else list(fitted)
    if not cand:
        return {
            "label": "NO ELIGIBLE SAMPLER", "best": None, "best_count": None, "gain": None,
            "test": None, "candidates": [], "n0": n0,
        }  # fmt: skip
    best = max(cand, key=lambda s: (counts[s], -cand.index(s)))
    gain = counts[best] - n0
    test = two_sd(counts[best], n0, n)
    if gain >= CONFIRM_GAIN and test == "HELPS":
        label = "CONFIRMED" if guard_valid else "CONFIRMED (copy guard void)"
    elif gain <= NOT_CONFIRMED_GAIN:
        label = "NOT CONFIRMED"
    else:
        label = "WEAK"
    return {
        "label": label, "best": best, "best_count": counts[best], "gain": gain, "test": test,
        "candidates": cand, "n0": n0,
    }  # fmt: skip


def diff_label(a: int, b: int, n: int, up: str, down: str) -> str:
    d, t = a - b, two_sd(a, b, n)
    if d >= CLEAR_DIFF and t == "HELPS":
        return up
    if d <= -CLEAR_DIFF and t == "HURTS":
        return down
    return "no clear difference"


def readings(
    n0: int, counts: dict, gmm_names: tuple[str, ...], temp_names: tuple[str, ...],
    best_count: int | None, n: int,
) -> dict:  # fmt: skip
    """R2a-R2e (spec 027)."""
    tg = max(counts[t] for t in temp_names) - n0
    if tg >= CONFIRM_GAIN:
        shrink = "shrinking N(0, I) closes the gap"
    elif tg <= NOT_CONFIRMED_GAIN:
        shrink = "shrinking does not help"
    else:
        shrink = "weak"
    ref = counts["recon_train"]
    gap = None if best_count is None or ref - n0 <= 0 else (best_count - n0) / (ref - n0)
    return {
        "R2a_shape": diff_label(
            counts["full"], counts["diag"], n, "correlations help", "correlations hurt"
        ),
        "R2b_width": diff_label(
            counts["full_agg"], counts["full"], n, "posterior width helps", "posterior width hurts"
        ),
        "R2c_modes": diff_label(
            max(counts[g] for g in gmm_names), counts["full"], n, "modes help", "modes hurt"
        ),
        "R2d_shrinkage": shrink,
        "R2e_gap_closed": gap,
    }


def beta_reading(gain_low_beta: int | None, gain_high_beta: int | None) -> str | None:
    """R3: does a higher beta leave less to gain from a fitted prior."""
    if gain_low_beta is None or gain_high_beta is None:
        return None
    d = gain_low_beta - gain_high_beta
    if d >= CLEAR_DIFF:
        return "higher β leaves less to gain"
    if d <= -CLEAR_DIFF:
        return "higher β leaves more to gain"
    return "no clear difference"


# --- Data and latent helpers -------------------------------------------------------------


def available_mb() -> float | None:
    """``MemAvailable`` in MiB from /proc/meminfo; None if unreadable."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        return None
    return None


def train_pass(
    ds: PoseImageDataset, models: list[ConvAutoencoder], batch_size: int
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """ONE pass over the train split: uint8 images [N, P], mask areas [N], and (mu, logvar)
    [N, d] float32 of every model (the only read of the train PNGs)."""
    n = len(ds)
    h, w = ds.image_size
    img = torch.empty((n, h * w), dtype=torch.uint8)
    area = torch.empty(n, dtype=torch.int64)
    mus = [torch.empty((n, m.latent_dim), dtype=torch.float32) for m in models]
    lvs = [torch.empty((n, m.latent_dim), dtype=torch.float32) for m in models]
    for m in models:
        m.eval()
    i = 0
    for b in DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0):
        k = b["image"].shape[0]
        img[i : i + k] = torch.round(b["image"].reshape(k, -1) * 255.0).to(torch.uint8)
        area[i : i + k] = b["mask"].reshape(k, -1).sum(1)
        with torch.no_grad():
            for j, m in enumerate(models):
                mu, lv = m.encode_dist(b["image"])
                mus[j][i : i + k] = mu.float()
                lvs[j][i : i + k] = lv.float()
        i += k
    return img, area, list(zip(mus, lvs, strict=True))


def latent_summary(mu: torch.Tensor, logvar: torch.Tensor) -> dict:
    var = mu.double().var(0, unbiased=False)
    s2 = logvar.double().exp().mean(0)
    return {
        "dim": int(mu.shape[1]),
        "mu_var_mean": float(var.mean()),
        "mu_var_max": float(var.max()),
        "active_dims": int((var > ACTIVE_VAR).sum()),
        "sigma2_mean": float(s2.mean()),
        "agg_var_mean": float((var + s2).mean()),
        "mu_norm_mean": float(mu.double().norm(dim=1).mean()),
    }


# --- The run -----------------------------------------------------------------------------


def _read_expected(spec_dir: str, what: str) -> tuple[dict, dict]:
    run = Path(spec_dir)
    try:
        samples = json.loads((run / "samples.json").read_text())
        conf = yaml.safe_load((run / "config.yaml").read_text())
    except (OSError, ValueError, yaml.YAMLError) as e:
        raise ConfigError(f"{what}: cannot read the expected sample run {run}: {e}") from e
    return samples, conf


def run_fitted_prior(
    cfg: FittedPriorConfig, argv: list[str] | None = None,
    log: Callable[[str], None] | None = None, only: str | None = None,
) -> Path:  # fmt: skip
    """Run the diagnostic; returns the run dir. Raises ``ConfigError`` / ``DatasetError`` /
    ``MemoryGuardError`` before creating anything, ``HarnessError`` / ``MemoryGuardError``
    after writing a partial record (spec 027 plan)."""
    t0 = time.monotonic()

    def say(msg: str) -> None:
        if log is not None:
            log(f"[{time.monotonic() - t0:.0f}s] {msg}")

    old_threads = torch.get_num_threads()
    torch.set_num_threads(cfg.threads)
    try:
        return _run(cfg, argv, say, only, t0)
    finally:
        torch.set_num_threads(old_threads)


def _run(
    cfg: FittedPriorConfig, argv: list[str] | None, say: Callable[[str], None],
    only: str | None, t0: float,
) -> Path:  # fmt: skip
    # --- preflight (nothing is created before it passes) ---
    avail = available_mb()
    if avail is not None and avail < cfg.min_available_mb:
        raise MemoryGuardError(
            f"available {avail:.0f} MiB < min_available_mb {cfg.min_available_mb:g}"
        )
    train_ds = PoseImageDataset(cfg.dataset_dir, split="train", split_file=cfg.split_file)
    held_ds = PoseImageDataset(cfg.dataset_dir, split=cfg.heldout_split, split_file=cfg.split_file)
    if len(train_ds) == 0 or len(held_ds) == 0:
        raise DatasetError("train or held-out split has no samples")
    specs = [c for c in cfg.checkpoints if only is None or c.name == only]
    if not specs:
        raise ConfigError(f"--only {only!r}: no such checkpoint in the config")
    image_size = tuple(train_ds.image_size)
    models, shas, paths, expecteds = [], [], [], []
    for spec in specs:
        model, path = _load(spec.checkpoint, spec.name)
        if not model.variational:
            raise ConfigError(f"{spec.name}: not a VAE (variational: false)")
        if tuple(model.image_size) != image_size:
            raise ConfigError(f"{spec.name}: image size {model.image_size} != dataset {image_size}")
        sha = sha256_file(path)
        expected, econf = _read_expected(spec.expected_sample_run, spec.name)
        if expected["checkpoint"]["sha256"] != sha:
            raise ConfigError(
                f"{spec.name}: {spec.expected_sample_run} is a record of another checkpoint"
            )
        want = {
            "seed": cfg.sampling_seed, "n_samples": cfg.n_samples, "n_recon": cfg.n_recon,
            "recon_split": cfg.heldout_split, "batch_size": cfg.batch_size,
            "iou_threshold": cfg.iou_threshold,
        }  # fmt: skip
        for key, val in want.items():
            if econf.get(key) != val:
                raise ConfigError(
                    f"{spec.name}: expected sample run has {key} {econf.get(key)!r}, config {val!r}"
                )
        models.append(model)
        shas.append(sha)
        paths.append(path)
        expecteds.append(expected)
    if max(cfg.gmm_components) > len(train_ds):
        raise ConfigError("gmm_components: larger than the number of train images")

    # --- run ---
    started = utc_now()
    run_dir = make_run_dir(cfg.run_root, cfg.run_name, started)
    write_yaml(run_dir / "config.yaml", cfg.to_dict())
    seed_everything(cfg.sampling_seed)
    split_sha = sha256_file(Path(cfg.split_file))
    dataset = {
        "name": train_ds.manifest["dataset_name"],
        "manifest_sha256": train_ds.manifest_sha256,
        "split_file_sha256": split_sha,
    }
    n_held = min(cfg.n_recon, len(held_ds))
    flag_n = copy_flag_count(cfg.n_samples, cfg.copy_quantile, cfg.copy_factor)
    record: dict = {
        "fitted_version": FITTED_VERSION,
        "complete": False,
        "dataset": dataset,
        "criteria": {
            "iou_threshold": cfg.iou_threshold,
            "largest_fraction": LARGEST_FRACTION,
            "area_percentiles": list(AREA_PERCENTILES),
            "area_bounds_px": None,
            "train_images": len(train_ds),
            "heldout_split": cfg.heldout_split,
            "n_heldout": n_held,
        },
        "settings": {
            "sampling_seed": cfg.sampling_seed,
            "em_seed": cfg.em_seed,
            "n_samples": cfg.n_samples,
            "temperatures": list(cfg.temperatures),
            "gmm_components": list(cfg.gmm_components),
            "em_max_iter": cfg.em_max_iter,
            "em_tol": cfg.em_tol,
            "reg_covar": cfg.reg_covar,
            "copy_quantile": cfg.copy_quantile,
            "copy_factor": cfg.copy_factor,
            "copy_flag_count": flag_n,
            "threads": cfg.threads,
            "gmm_seed": cfg.sampling_seed + GMM_SEED_OFFSET,
            "pick_seed": cfg.sampling_seed + PICK_SEED_OFFSET,
        },  # fmt: skip
        "checkpoints": {},
        "beta_reading": None,
    }
    ck_info = {
        s.name: {"path": str(p), "sha256": h} for s, p, h in zip(specs, paths, shas, strict=True)
    }

    def write_record() -> None:
        write_json_exact(run_dir / "fitted_prior.json", record)

    def write_info(status: str) -> None:
        write_json_exact(
            run_dir / "run_info.json",
            {
                "argv": list(sys.argv if argv is None else argv),
                "cwd": str(Path.cwd()),
                "git": git_info(),
                "env": environment_summary(),
                "threads": cfg.threads,
                "dataset": dataset
                | {"dir": cfg.dataset_dir, "checksums_sha256": checksums_sha256(cfg.dataset_dir)},
                "checkpoints": ck_info,
                "started_utc": started.isoformat(),
                "finished_utc": utc_now().isoformat(),
                "wall_s": round(time.monotonic() - t0, 1),
                "peak_rss_mb": peak_rss_mb(),
                "status": status,
            },
        )

    train_u8, areas, enc = train_pass(train_ds, models, cfg.batch_size)
    lo, hi = (float(v) for v in np.percentile(areas.numpy(), AREA_PERCENTILES))
    record["criteria"]["area_bounds_px"] = [lo, hi]
    say(f"train {train_u8.shape[0]} images; area bounds [{lo:.0f}, {hi:.0f}] px")
    xv = _val_images(held_ds, n_held, cfg.batch_size)
    real_rec, real_idx, real_mse = score_full(
        xv.reshape(xv.shape[0], -1), train_u8, lo, hi, cfg.iou_threshold, image_size
    )
    bs = cfg.batch_size
    order = set_order(cfg)
    fitted = fitted_names(cfg)
    temps = tuple(temp_name(t) for t in cfg.temperatures)
    gmm_names = tuple(f"gmm{k}" for k in cfg.gmm_components)
    gains: dict[str, int | None] = {}

    for spec, model, sha, expected, (mu, lv) in zip(
        specs, models, shas, expecteds, enc, strict=True
    ):
        tc = time.monotonic()
        d = model.latent_dim
        eps = torch.randn(
            cfg.n_samples, d, generator=torch.Generator().manual_seed(cfg.sampling_seed)
        )
        entry: dict = {
            "checkpoint": ck_info[spec.name],
            "expected_sample_run": spec.expected_sample_run,
        }
        record["checkpoints"][spec.name] = entry
        # 1. harness
        sets: dict[str, dict] = {}
        kept: dict[str, torch.Tensor] = {}
        pi = decode_batches(model, eps, bs)
        prior_rec, prior_idx, prior_mse = score_full(
            pi, train_u8, lo, hi, cfg.iou_threshold, image_size
        )
        kept["prior"] = pi[: cfg.figure_rows].clone()
        del pi
        with torch.no_grad():
            mu_v = torch.cat([model.encode(xv[i : i + bs]) for i in range(0, len(xv), bs)])
        ri = decode_batches(model, mu_v, bs)
        rv_rec, rv_idx, rv_mse = score_full(ri, train_u8, lo, hi, cfg.iou_threshold, image_size)
        kept["recon_val"] = ri[: cfg.figure_rows].clone()
        del ri
        thr = copy_threshold(rv_mse, cfg.copy_quantile)
        sets["prior"] = extend_record(prior_rec, prior_idx, prior_mse, thr, flag_n)
        sets["recon_val"] = extend_record(rv_rec, rv_idx, rv_mse, thr, flag_n)
        harness = harness_check(sets, expected, sha, [lo, hi])
        entry["harness"] = harness
        entry["sets"] = dict(sets)
        say(f"{spec.name}: harness {'PASS' if harness['pass'] else 'FAIL'}")
        if not harness["pass"]:
            write_record()
            write_info("harness_mismatch")
            raise HarnessError(f"{spec.name}: {'; '.join(harness['mismatches'])}")
        # 2. latent summary and fits
        entry["latent"] = latent_summary(mu, lv)
        gmms: dict[str, GMM] = {}
        fits: dict[str, dict] = {}
        tf = time.monotonic()
        diag = fit_gaussian(mu, cfg.reg_covar, diagonal=True)
        full = fit_gaussian(mu, cfg.reg_covar)
        extra = lv.double().exp().mean(0)
        full_agg = fit_gaussian(mu, cfg.reg_covar, extra_var=extra)
        say(f"{spec.name}: fit diag, full, full_agg {time.monotonic() - tf:.1f}s")
        for k in cfg.gmm_components:
            tf = time.monotonic()
            gm = fit_gmm(mu, k, cfg.em_seed, cfg.reg_covar, cfg.em_max_iter, cfg.em_tol)
            gmms[f"gmm{k}"] = gm
            fit_s = round(time.monotonic() - tf, 1)
            fits[f"gmm{k}"] = {
                "n_iter": gm.n_iter,
                "converged": gm.converged,
                "mean_log_likelihood": gm.mean_log_likelihood[-1] if gm.n_iter else None,
                "weight_min": float(gm.weights.min()),
                "weight_max": float(gm.weights.max()),
                "fit_s": fit_s,
            }
            say(f"{spec.name}: fit gmm{k} {fit_s}s, {gm.n_iter} iter, converged {gm.converged}")
        entry["fits"] = fits
        # 3. train images of agg_post / recon_train
        pick = torch.randperm(
            len(train_ds),
            generator=torch.Generator().manual_seed(cfg.sampling_seed + PICK_SEED_OFFSET),
        )[: min(cfg.n_samples, len(train_ds))]
        # 4. the other sets
        for name in order:
            if name in ("prior", "recon_val"):
                continue
            if name.startswith("prior_t"):
                z = cfg.temperatures[temps.index(name)] * eps
            elif name == "diag":
                z = sample_gaussian(diag, eps)
            elif name == "full":
                z = sample_gaussian(full, eps)
            elif name == "full_agg":
                z = sample_gaussian(full_agg, eps)
            elif name.startswith("gmm"):
                z = sample_gmm(gmms[name], eps, cfg.sampling_seed + GMM_SEED_OFFSET)[0]
            elif name == "agg_post":
                z = mu[pick] + torch.exp(0.5 * lv[pick]) * eps[: len(pick)]
            else:  # recon_train
                z = mu[pick]
            imgs = decode_batches(model, z, bs)
            rec, idx, mse = score_full(imgs, train_u8, lo, hi, cfg.iou_threshold, image_size)
            sets[name] = extend_record(rec, idx, mse, thr, flag_n)
            kept[name] = imgs[: cfg.figure_rows].clone()
            del imgs, z
            s = sets[name]
            say(f"{spec.name}: {name} {s['valid']}/{s['n']} copy {s['copy_count']}")
            entry["sets"] = dict(sets)
            if peak_rss_mb() > cfg.mem_limit_mb:
                write_record()
                write_info("memory_guard")
                raise MemoryGuardError(
                    f"peak RSS {peak_rss_mb():.0f} MiB > mem_limit_mb {cfg.mem_limit_mb:g}"
                )
        # 5-6. sets in order, real held-out, rules
        ordered = {name: sets[name] for name in order}
        ordered["real_heldout"] = extend_record(real_rec, real_idx, real_mse, thr, flag_n)
        entry["sets"] = ordered
        entry["copy_threshold_mse"] = thr
        guard_valid = ordered["recon_train"]["copying"]
        entry["copy_guard_valid"] = guard_valid
        counts = {s: ordered[s]["valid"] for s in order}
        copying = {s: ordered[s]["copying"] for s in order}
        verdict = holes_verdict(
            ordered["prior"]["valid"], counts, copying, fitted, cfg.n_samples, guard_valid
        )
        entry["verdict"] = verdict
        entry["readings"] = readings(
            ordered["prior"]["valid"],
            counts,
            gmm_names,
            temps,
            verdict["best_count"],
            cfg.n_samples,
        )
        entry["wall_s"] = round(time.monotonic() - tc, 1)
        gains[spec.name] = verdict["gain"]
        # 7. write
        write_record()
        grid_figure([(s, kept[s][: cfg.figure_rows]) for s in order], image_size).save(
            run_dir / f"samples_{spec.name}.png", format="PNG"
        )
        say(f"{spec.name}: R1 {verdict['label']}")
    # 10. beta reading
    if len(gains) >= 2 and {"beta0.1-seed0", "beta0.3"} <= set(gains):
        record["beta_reading"] = beta_reading(gains["beta0.1-seed0"], gains["beta0.3"])
    record["complete"] = True
    write_record()
    write_info("complete")
    return run_dir


__all__ = ["run_fitted_prior"]
