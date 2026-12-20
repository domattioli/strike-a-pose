# Implementation Plan: Fitted latent prior diagnostic

Input: [spec.md](spec.md). Branch `027-fitted-prior`, worktree `/home/user/sap-fp`.

## Environment (no second `.venv`)

Every command runs from the worktree with the main checkout's environment:

    cd /home/user/sap-fp
    export PYTHONPATH=/home/user/sap-fp/src
    PY=/home/user/strike-a-pose/.venv/bin/python
    RUFF=/home/user/strike-a-pose/.venv/bin/ruff

Import check (must print a path under `/home/user/sap-fp/src`):

    PYTHONPATH=/home/user/sap-fp/src /home/user/strike-a-pose/.venv/bin/python -c "import strike_a_pose.eval.fitted_prior as m; print(m.__file__)"

Never `uv run`, `uv sync` or `uv lock` in the worktree (it would build a second 5.5 GB
environment or touch the lock). The worktree's `runs/`, `data/`, `assets/` are git-ignored.

## Files

| file | status | content |
|---|---|---|
| `src/strike_a_pose/eval/fitted_prior_config.py` | new | `CheckpointSpec`, `FittedPriorConfig`, `config_from_dict`, `load_config` |
| `src/strike_a_pose/eval/fitted_prior.py` | new | fits, EM, samplers, scorer, guards, rules, `run_fitted_prior` |
| `src/strike_a_pose/eval/cli.py` | edit | subcommand `fitted-prior`, `_fitted_prior`, exit codes 3 and 5 |
| `configs/smpl_proc_v3/fitted_prior_027.yaml` | new | the run |
| `configs/fitted_prior_fixture.yaml` | new | tests |
| `tests/test_fitted_prior.py` | new | unit + fixture tests |

Nothing else changes. In particular `src/strike_a_pose/eval/sample.py`,
`src/strike_a_pose/train/`, `uv.lock`, `pyproject.toml` stay byte-identical.

## Config module `fitted_prior_config.py`

Model on `sample_config.py` (same `_is_int`, error style, `ConfigError` from `.config`,
`RUN_NAME_RE` from `strike_a_pose.runlog`).

    @dataclass(frozen=True)
    class CheckpointSpec:
        name: str                 # matches RUN_NAME_RE; unique
        checkpoint: str           # VAE .pt
        expected_sample_run: str  # committed `strike-a-pose-eval sample` run dir of that checkpoint

    @dataclass(frozen=True)
    class FittedPriorConfig:
        dataset_dir: str
        split_file: str
        checkpoints: tuple[CheckpointSpec, ...]
        run_name: str = "fitted-prior"
        run_root: str = "runs"
        heldout_split: str = "val"        # "val" | "test" (the fixture has no val poses)
        sampling_seed: int = 0
        em_seed: int = 0
        n_samples: int = 1024
        n_recon: int = 1024
        batch_size: int = 256
        iou_threshold: float = 0.075
        temperatures: tuple[float, ...] = (0.85, 0.7)
        gmm_components: tuple[int, ...] = (10, 50)
        em_max_iter: int = 100
        em_tol: float = 1e-3
        reg_covar: float = 1e-4
        copy_quantile: float = 0.05
        copy_factor: float = 2.0
        threads: int = 2
        mem_limit_mb: float = 8000.0
        min_available_mb: float = 7000.0
        figure_rows: int = 4

        def to_dict(self) -> dict  # asdict, then tuples -> lists and checkpoints -> list of dicts
        def with_overrides(self, **kw) -> "FittedPriorConfig"  # as SampleConfig (None values ignored)

`config_from_dict(data)` raises `ConfigError` for: not a mapping; unknown keys; missing
`dataset_dir`, `split_file` or `checkpoints`; empty or non-string `dataset_dir`, `split_file`,
`run_name`, `run_root`; `run_name` not matching `RUN_NAME_RE`; `heldout_split` not in
`("val", "test")`; `checkpoints` not a non-empty list of mappings with exactly the keys
`name`, `checkpoint`, `expected_sample_run` (non-empty strings), duplicate names, a name not
matching `RUN_NAME_RE`; `sampling_seed` / `em_seed` not an int ≥ 0; `n_samples`, `n_recon`,
`batch_size`, `em_max_iter`, `threads` not an int ≥ 1; `figure_rows` not an int in 1..64;
`iou_threshold` not a number in (0, 1); `temperatures` not a non-empty list of numbers in
(0, 1) without duplicates; `gmm_components` not a non-empty list of ints ≥ 1 without
duplicates; `em_tol`, `reg_covar`, `mem_limit_mb` not a finite number > 0; `min_available_mb`
not a finite number ≥ 0; `copy_quantile` not in (0, 0.5]; `copy_factor` not ≥ 1. Bools are
rejected wherever a number is expected. Floats are stored as `float`, lists as tuples,
checkpoints as `tuple[CheckpointSpec, ...]`. `load_config(path)` reads YAML (`yaml.safe_load`)
and calls `config_from_dict`; read errors raise `ConfigError`.

## Module `fitted_prior.py`

Imports (no others beyond the standard library, `numpy`, `torch`, `yaml`):
`DatasetError, PoseImageDataset` from `strike_a_pose.data`; `sha256_file` from
`strike_a_pose.datagen.assets`; `ConvAutoencoder` from `strike_a_pose.models`;
`checksums_sha256, environment_summary, git_info, make_run_dir, peak_rss_mb, round_sig,
seed_everything, utc_now, write_json_exact, write_yaml` from `strike_a_pose.runlog`;
`ConfigError` from `.config`; `FittedPriorConfig` from `.fitted_prior_config`;
`GenEntry, compare_prior` from `.generative`; `grid_figure` from `.report`;
`AREA_PERCENTILES, LARGEST_FRACTION, NN_CHUNK, _load, _train_arrays, _val_images, classify,
decode_batches, nn_mse` from `.sample` (`_train_arrays` only for the test's reference; the
module itself uses `train_pass`).

Constants:

    FITTED_VERSION = 1
    CONFIRM_GAIN = 80        # counts: two training-seed ranges (spec 027 R1)
    NOT_CONFIRMED_GAIN = 40  # counts: one training-seed range (slice 024)
    CLEAR_DIFF = 40          # counts: R2 / R3 "clear" difference
    GMM_SEED_OFFSET = 1      # component draws: Generator().manual_seed(sampling_seed + 1)
    PICK_SEED_OFFSET = 2     # train images of agg_post / recon_train: seed sampling_seed + 2
    KMEANS_ITERS = 10
    ACTIVE_VAR = 0.01        # a latent dimension is "active" when var(mu) > 0.01
    HARNESS_PAIRS = (("prior", "vae_prior"), ("recon_val", "vae_recon_val"))
    HARNESS_INT_KEYS = ("n", "fail_empty", "fail_area", "fail_components")
    LABELS = ("CONFIRMED", "CONFIRMED (copy guard void)", "WEAK", "NOT CONFIRMED", "NO ELIGIBLE SAMPLER")

    class HarnessError(RuntimeError): ...
    class MemoryGuardError(RuntimeError): ...

Set names (helpers):

    def temp_name(t: float) -> str: return f"prior_t{t:g}"          # 0.85 -> "prior_t0.85"
    def fitted_names(cfg) -> tuple[str, ...]:
        return ("diag", "full", "full_agg", *(f"gmm{k}" for k in cfg.gmm_components))
    def set_order(cfg) -> tuple[str, ...]:
        return ("prior", *(temp_name(t) for t in cfg.temperatures), *fitted_names(cfg),
                "agg_post", "recon_train", "recon_val")

### Gaussian fits

    @dataclass(frozen=True)
    class Gaussian:
        mean: torch.Tensor  # [d] float64
        chol: torch.Tensor  # [d, d] float64, lower triangular (diagonal for diag fits)

    def fit_gaussian(x, reg, diagonal=False, extra_var=None) -> Gaussian

`x` [N, d] is cast to float64. `mean = x.mean(0)`; `xc = x - mean`; `cov = xc.T @ xc / N`
(population). If `extra_var` [d] is given: `cov = cov + torch.diag(extra_var.double())`. If
`diagonal`: `cov = torch.diag(torch.diagonal(cov))`. Then `cov = cov + reg * I` and
`chol = torch.linalg.cholesky(cov)`.

    def sample_gaussian(g: Gaussian, eps: torch.Tensor) -> torch.Tensor:
        return (g.mean + eps.double() @ g.chol.T).float()

### GMM (torch EM, float64)

    @dataclass(frozen=True)
    class GMM:
        weights: torch.Tensor               # [K] float64
        means: torch.Tensor                 # [K, d]
        chols: torch.Tensor                 # [K, d, d] lower triangular
        mean_log_likelihood: tuple[float, ...]  # one per E-step, nats per point
        converged: bool
        @property
        def n_iter(self) -> int: return len(self.mean_log_likelihood)

    def sq_dist(x, c) -> torch.Tensor  # [N, K] = (x*x).sum(1, keepdim=True) + (c*c).sum(1)[None] - 2 x @ c.T, clamp_min(0)
    def kmeans_assign(x, k, seed, iters=KMEANS_ITERS) -> torch.Tensor  # [N] int64 labels
    def gmm_log_prob(x, weights, means, chols) -> torch.Tensor  # [N, K]
    def fit_gmm(x, k, seed, reg, max_iter, tol) -> GMM
    def sample_gmm(gmm: GMM, eps, seed) -> tuple[torch.Tensor, torch.Tensor]  # (z float32 [n, d], comp int64 [n])

`kmeans_assign` (x float64 [N, d]): `g = torch.Generator().manual_seed(seed)`; first centre
index `int(torch.randint(N, (1,), generator=g))`; `d2 = sq_dist(x, x[[i]])[:, 0]`; for each
further centre: weights `p = d2` if `float(d2.sum()) > 0` else `torch.ones_like(d2)`, index
`int(torch.multinomial(p, 1, generator=g))`, then `d2 = torch.minimum(d2, sq_dist(x, x[[j]])[:, 0])`.
Centres `c = x[indices].clone()`. Then `iters` Lloyd steps: `a = sq_dist(x, c).argmin(1)`;
for each k with any member, `c[k] = x[a == k].mean(0)` (an empty cluster keeps its centre).
Return `sq_dist(x, c).argmin(1)`.

`gmm_log_prob`: for each k, `sol = torch.linalg.solve_triangular(chols[k], (x - means[k]).T,
upper=False)`; `out[:, k] = log(weights[k]) - 0.5 * (d * log(2π) + 2 * log(diag(chols[k])).sum()
+ (sol * sol).sum(0))`.

`fit_gmm`: `ValueError` unless `1 <= k <= N`. `x = x.double()`. Responsibilities
`r = one_hot(kmeans_assign(x, k, seed), k).double()`. M-step (a nested function used for the
init and after every E-step): `nk = r.sum(0) + 10 * torch.finfo(torch.float64).eps`;
`weights = nk / N`; `means = (r.T @ x) / nk[:, None]`; for each k: `dk = x - means[k]`,
`chols[k] = cholesky((r[:, k, None] * dk).T @ dk / nk[k] + reg * I)`. Loop `it` in
`range(max_iter)`: E-step `lp = gmm_log_prob(...)`, `ll = torch.logsumexp(lp, 1)`,
append `float(ll.mean())`, `r = torch.exp(lp - ll[:, None])`; M-step; if `it >= 1` and
`abs(hist[-1] - hist[-2]) < tol`: `converged = True`, break. Return the post-M-step
parameters.

`sample_gmm`: `g = torch.Generator().manual_seed(seed)`; `comp = torch.multinomial(gmm.weights,
n, replacement=True, generator=g)`; `z = gmm.means[comp] + torch.einsum("nij,nj->ni",
gmm.chols[comp], eps.double())`; return `(z.float(), comp)`.

### Scoring, copy guard, harness

    def score_full(images, train_u8, lo, hi, threshold, image_size, chunk=NN_CHUNK)
        -> tuple[dict, torch.Tensor, torch.Tensor]   # (record, nn idx, nn mse float64 [n])

Same body as `sample.score_set` (same keys, same values, `classify` and `nn_mse` from
`sample`), but it also returns the per-sample MSE. A test asserts its record and indices equal
`score_set`'s on the same input.

    def copy_threshold(ref_mse, q) -> float: return float(torch.quantile(ref_mse.double(), q))
    def copy_flag_count(n, q, factor) -> int: return math.ceil(factor * q * n)
    def extend_record(rec, idx, mse, threshold, flag_n) -> dict

`extend_record` returns `rec | {"valid": n - fail_empty - fail_area - fail_components,
"copy_count": int((mse < threshold).sum()), "copying": copy_count >= flag_n, "nn_mse_p05":
float(torch.quantile(mse, 0.05)), "unique_nn": int(idx.unique().numel())}` (for n = 0:
`nn_mse_p05` None, `unique_nn` 0).

    def harness_check(got: dict, expected: dict, sha256: str, area_bounds: list[float]) -> dict

`got` = `{"prior": extended record, "recon_val": extended record}`; `expected` = the parsed
`samples.json` of the expected sample run. For each `(ours, theirs)` in `HARNESS_PAIRS`: each
key of `HARNESS_INT_KEYS` must be equal; `got[ours]["valid"] == round(e["valid_fraction"] *
e["n"])`; `round_sig(got[ours]["foreground_px_mean"]) == e["foreground_px_mean"]`. Also
`list(area_bounds) == expected["criteria"]["area_bounds_px"]` and `sha256 ==
expected["checkpoint"]["sha256"]`. Each failed comparison appends a string
`f"{ours}.{key}: {got} != {expected}"` (`"area_bounds_px: …"`, `"checkpoint.sha256: …"`).
Returns `{"pass": not mismatches, "mismatches": [...], "expected_valid": {"prior": int,
"recon_val": int}, "nn_mse_mean_rel_diff": {ours: abs(g - e) / e}}`.

### Rules (spec R1–R3)

    def two_sd(a: int, b: int, n: int) -> str  # compare_prior(GenEntry("a", {}, {}, a / n, n, None, None), GenEntry("b", …, b / n, …))[0]
    def holes_verdict(n0, counts, copying, fitted, n, guard_valid) -> dict
    def diff_label(a, b, n, up, down) -> str
    def readings(n0, counts, gmm_names, temp_names, best_count, n) -> dict
    def beta_reading(gain_low_beta, gain_high_beta) -> str | None

`holes_verdict`: candidates = `[s for s in fitted if not copying[s]]` when `guard_valid`, else
all of `fitted`. No candidates → `{"label": "NO ELIGIBLE SAMPLER", "best": None,
"best_count": None, "gain": None, "test": None, "candidates": [], "n0": n0}`. Else `best` =
the candidate with the largest count (ties: the first in `fitted` order), `gain =
counts[best] - n0`, `test = two_sd(counts[best], n0, n)`. Label: `gain >= CONFIRM_GAIN and
test == "HELPS"` → "CONFIRMED" (or "CONFIRMED (copy guard void)" when not `guard_valid`);
`gain <= NOT_CONFIRMED_GAIN` → "NOT CONFIRMED"; else "WEAK".

`diff_label(a, b, n, up, down)`: `d = a - b`; `t = two_sd(a, b, n)`; `d >= CLEAR_DIFF and t ==
"HELPS"` → `up`; `d <= -CLEAR_DIFF and t == "HURTS"` → `down`; else "no clear difference".

`readings` returns `{"R2a_shape": diff_label(full, diag, …, "correlations help",
"correlations hurt"), "R2b_width": diff_label(full_agg, full, …, "posterior width helps",
"posterior width hurts"), "R2c_modes": diff_label(max over gmm_names, full, …, "modes help",
"modes hurt"), "R2d_shrinkage": "shrinking N(0, I) closes the gap" if tg >= CONFIRM_GAIN else
"shrinking does not help" if tg <= NOT_CONFIRMED_GAIN else "weak" (tg = max over temp_names −
n0), "R2e_gap_closed": None if best_count is None or recon_train − n0 <= 0 else (best_count −
n0) / (recon_train − n0)}`.

`beta_reading(a, b)`: None if either is None; `a - b >= CLEAR_DIFF` → "higher β leaves less to
gain"; `<= -CLEAR_DIFF` → "higher β leaves more to gain"; else "no clear difference".

### Data and latent helpers

    def available_mb() -> float | None   # MemAvailable from /proc/meminfo in MiB; None if unreadable
    def train_pass(ds, models, batch_size) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]
    def latent_summary(mu, logvar) -> dict

`train_pass`: ONE `DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)` loop.
Per batch: the uint8 image rows and mask areas exactly as `sample._train_arrays`
(`torch.round(b["image"].reshape(m, -1) * 255.0).to(torch.uint8)`, `b["mask"].reshape(m,
-1).sum(1)`), and under `torch.no_grad()` for every model `mu, lv = model.encode_dist(b["image"])`
stored as float32 into preallocated `[N, d]` tensors. Returns `(train_u8, areas, [(mu, logvar)
per model])`. This is the only read of the train PNGs.

`latent_summary`: `var = mu.double().var(0, unbiased=False)`, `s2 = logvar.double().exp().mean(0)`;
returns `{"dim", "mu_var_mean", "mu_var_max", "active_dims" (var > ACTIVE_VAR),
"sigma2_mean", "agg_var_mean" ((var + s2).mean()), "mu_norm_mean"}`.

### `run_fitted_prior(cfg, argv=None, log=None, only=None) -> Path`

`say = log or (lambda _m: None)`; every log line starts with `f"[{elapsed:.0f}s] "`.
`old = torch.get_num_threads()`; `torch.set_num_threads(cfg.threads)`; everything below runs
in `try: … finally: torch.set_num_threads(old)`.

Preflight (any failure raises before a run dir exists):

1. `a = available_mb()`; if `a is not None and a < cfg.min_available_mb` → `MemoryGuardError`.
2. `train_ds = PoseImageDataset(cfg.dataset_dir, split="train", split_file=cfg.split_file)`,
   `held_ds = PoseImageDataset(…, split=cfg.heldout_split, …)`; an empty one → `DatasetError`.
3. Checkpoints = `cfg.checkpoints` filtered by `only` (an unknown name → `ConfigError`). For
   each: `model, path = _load(spec.checkpoint, spec.name)`; not variational → `ConfigError`;
   image size ≠ dataset → `ConfigError`; `sha = sha256_file(path)`; read
   `<expected_sample_run>/samples.json` and `config.yaml` (missing → `ConfigError`);
   `expected["checkpoint"]["sha256"] != sha` → `ConfigError("… is a record of another
   checkpoint")`; the record's `seed`, `n_samples`, `n_recon`, `recon_split`, `batch_size`,
   `iou_threshold` must equal `sampling_seed`, `n_samples`, `n_recon`, `heldout_split`,
   `batch_size`, `iou_threshold` → else `ConfigError`.
4. `max(cfg.gmm_components) > len(train_ds)` → `ConfigError`.

Run:

5. `started = utc_now()`; `run_dir = make_run_dir(cfg.run_root, cfg.run_name, started)`;
   write `config.yaml` (`cfg.to_dict()`); `seed_everything(cfg.sampling_seed)`.
6. `train_u8, areas, enc = train_pass(train_ds, models, cfg.batch_size)`;
   `lo, hi = np.percentile(areas.numpy(), AREA_PERCENTILES)` as floats; log the bounds.
7. `xv = _val_images(held_ds, min(cfg.n_recon, len(held_ds)), cfg.batch_size)`; score the real
   images `xv.reshape(n, -1)` with `score_full` → `real_rec, real_idx, real_mse`.
8. `flag_n = copy_flag_count(cfg.n_samples, cfg.copy_quantile, cfg.copy_factor)`.
9. Per checkpoint (config order), with `d = model.latent_dim`,
   `eps = torch.randn(cfg.n_samples, d, generator=torch.Generator().manual_seed(cfg.sampling_seed))`:
   1. Harness: decode `eps` (`decode_batches(model, eps, cfg.batch_size)`) → score `prior`;
      `mu_v = torch.cat([model.encode(xv[i:i+bs]) for i in range(0, len(xv), bs)])` under
      `torch.no_grad()`, decode → score `recon_val`. `thr = copy_threshold(recon_val mse,
      cfg.copy_quantile)`; extend both records. `harness_check(...)`. On fail: write the
      record (this checkpoint has only `harness` and `sets` {prior, recon_val}), write
      `run_info.json` with `status: "harness_mismatch"`, raise `HarnessError` (the run stops).
   2. `mu, lv = enc[i]`; `latent = latent_summary(mu, lv)`. Fits, each timed and logged:
      `diag = fit_gaussian(mu, reg, diagonal=True)`, `full = fit_gaussian(mu, reg)`,
      `full_agg = fit_gaussian(mu, reg, extra_var=lv.double().exp().mean(0))`, and per K
      `fit_gmm(mu, K, cfg.em_seed, reg, cfg.em_max_iter, cfg.em_tol)`. Record per GMM
      `{"n_iter", "converged", "mean_log_likelihood" (last), "weight_min", "weight_max",
      "fit_s"}`.
   3. `pick = torch.randperm(len(train_ds), generator=Generator().manual_seed(sampling_seed +
      PICK_SEED_OFFSET))[:min(cfg.n_samples, len(train_ds))]`.
   4. For each name of `set_order(cfg)` except `prior` and `recon_val`, build z:
      `prior_t{T}` → `T * eps`; `diag` / `full` / `full_agg` → `sample_gaussian(fit, eps)`;
      `gmm{K}` → `sample_gmm(fit, eps, sampling_seed + GMM_SEED_OFFSET)[0]`; `agg_post` →
      `mu[pick] + torch.exp(0.5 * lv[pick]) * eps[:len(pick)]`; `recon_train` → `mu[pick]`.
      Decode (`decode_batches`, batch `cfg.batch_size`), `score_full`, `extend_record` with
      `thr`, keep `images[:cfg.figure_rows]` for the figure, delete the decoded set, log
      `name valid/n copy_count`. After each set: if `peak_rss_mb() > cfg.mem_limit_mb`, write
      the partial record and `run_info.json` (`status: "memory_guard"`), raise
      `MemoryGuardError`.
   5. `sets` = all of `set_order(cfg)` in that order, plus `real_heldout` = `extend_record(real_rec,
      real_idx, real_mse, thr, flag_n)` (copy fields descriptive only).
   6. `guard_valid = sets["recon_train"]["copying"]`; `counts = {s: sets[s]["valid"]}`;
      `copying = {s: sets[s]["copying"]}`; `verdict = holes_verdict(n0=sets["prior"]["valid"],
      counts, copying, fitted_names(cfg), cfg.n_samples, guard_valid)`; `readings(...)`.
   7. Rewrite `fitted_prior.json` (`write_json_exact`), save `samples_<name>.png`
      (`grid_figure([(s, kept[s]) for s in set_order(cfg)], image_size)`), log the R1 label.
10. After all checkpoints: if at least two passed and their names include `beta0.1-seed0` and
    `beta0.3`, `"beta_reading"` = `beta_reading(gain of beta0.1-seed0, gain of beta0.3)`, else
    None. Write `fitted_prior.json` with `"complete": true` and `run_info.json` (`status:
    "complete"`). Return `run_dir`.

`fitted_prior.json`:

    {
      "fitted_version": 1,
      "complete": bool,
      "dataset": {"name", "manifest_sha256", "split_file_sha256"},
      "criteria": {"iou_threshold", "largest_fraction", "area_percentiles", "area_bounds_px",
                   "train_images", "heldout_split", "n_heldout"},
      "settings": {"sampling_seed", "em_seed", "n_samples", "temperatures", "gmm_components",
                   "em_max_iter", "em_tol", "reg_covar", "copy_quantile", "copy_factor",
                   "copy_flag_count", "threads", "gmm_seed", "pick_seed"},
      "checkpoints": {
        "<name>": {
          "checkpoint": {"path", "sha256"}, "expected_sample_run": str,
          "harness": {...}, "latent": {...}, "fits": {"gmm10": {...}, ...},
          "copy_threshold_mse": float, "copy_guard_valid": bool,
          "sets": {"prior": {...}, ..., "recon_val": {...}, "real_heldout": {...}},
          "verdict": {...}, "readings": {...}, "wall_s": float
        }
      },
      "beta_reading": str | null
    }

`run_info.json`: `argv`, `cwd`, `git` (`git_info()`), `env` (`environment_summary()`),
`threads`, `dataset` (as in `sample.py`, with `dir` and `checksums_sha256`), `checkpoints`
(name → path, sha256), `started_utc`, `finished_utc`, `wall_s`, `peak_rss_mb`, `status`.

## CLI (`cli.py`)

Add `EXIT_HARNESS, EXIT_MEMORY = 3, 5` beside the existing constants. Subparser:

    f = sub.add_parser("fitted-prior",
        help="score decoded samples of densities fitted to a VAE's train mu (spec 027)")
    f.add_argument("--config", required=True, help="fitted-prior config YAML")
    f.add_argument("--run-root", default=None, help="override config run_root")
    f.add_argument("--only", default=None, help="run one checkpoint of the config, by name")
    f.add_argument("--threads", type=int, default=None, help="override config threads")

Dispatch `if a.cmd == "fitted-prior": return _fitted_prior(a, full_argv)` next to the others.
`_fitted_prior` (heavy imports inside, as `_sample`): load + `with_overrides(run_root=…,
threads=…)`, call `run_fitted_prior(cfg, argv=argv, log=lambda m: print(m, flush=True),
only=a.only)`; map `ConfigError` → 2, `DatasetError` → 1, `FileExistsError` → 4,
`HarnessError` → 3 (`print(f"harness mismatch: {e}", file=sys.stderr)`), `MemoryGuardError` →
5 (`print(f"memory guard: {e}", file=sys.stderr)`). On success print `wrote <dir>` and per
checkpoint `"  <name>: harness PASS|FAIL; R1 <label>"` then per set
`"    <set>: valid <valid>/<n> copy <copy_count>"` plus `" COPYING"` when flagged.

## Configs

`configs/smpl_proc_v3/fitted_prior_027.yaml`:

    # Fitted latent prior diagnostic (spec 027). Descriptive only; the 021 goal stays closed.
    # Run from the worktree with the main checkout's .venv (specs/027-fitted-prior/plan.md "Run").
    run_name: fitted-prior-027-smpl_proc_v3
    run_root: runs                         # git-ignored (the worktree's runs/)
    dataset_dir: /home/user/strike-a-pose/data/generated/smpl_proc_v3
    split_file: splits/smpl_proc_v3.json
    heldout_split: val
    sampling_seed: 0                       # eps = the recorded prior z of every sample run
    em_seed: 0
    n_samples: 1024
    n_recon: 1024
    batch_size: 256
    iou_threshold: 0.075
    temperatures: [0.85, 0.7]
    gmm_components: [10, 50]
    em_max_iter: 100
    em_tol: 1.0e-3                         # nats per point (scikit-learn default)
    reg_covar: 1.0e-4
    copy_quantile: 0.05
    copy_factor: 2.0                       # COPYING: copy_count >= 103 of 1024
    threads: 2
    mem_limit_mb: 8000
    min_available_mb: 7000
    figure_rows: 4
    checkpoints:
      - name: beta0.1-seed0
        checkpoint: /home/user/strike-a-pose/runs/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T223100Z/best.pt
        expected_sample_run: docs/results/022-head-on-z/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z
      - name: beta0.3
        checkpoint: /home/user/strike-a-pose/runs/ae-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3-20261209T215004Z/best.pt
        expected_sample_run: docs/results/023-beta-up/sample-l128-vae-beta0.3-pose-l0.03-e10-smpl_proc_v3-20261209T224312Z

`configs/fitted_prior_fixture.yaml` (matches `configs/sample_fixture.yaml` where the harness
needs it):

    # Fitted latent prior diagnostic (spec 027): fixture (tests). Tests replace `checkpoints`.
    run_name: fitted-prior-fixture
    run_root: runs
    dataset_dir: tests/fixtures/smpl_fixture
    split_file: splits/smpl_fixture.json
    heldout_split: test                    # the fixture split has no val poses
    sampling_seed: 0
    em_seed: 0
    n_samples: 8
    n_recon: 4
    batch_size: 4
    iou_threshold: 0.075
    temperatures: [0.85, 0.7]
    gmm_components: [2]
    em_max_iter: 20
    em_tol: 1.0e-3
    reg_covar: 1.0e-4
    copy_quantile: 0.05
    copy_factor: 2.0
    threads: 1
    mem_limit_mb: 1000000
    min_available_mb: 0
    figure_rows: 2
    checkpoints:
      - name: vae-fixture
        checkpoint: runs/vae-fixture/checkpoint.pt
        expected_sample_run: runs/sample-fixture

## Run (block C)

Preconditions: block B committed; `git status --short` empty; `free -m` available ≥ 7,000 MB.
Slice 026 may be training (≈ 6.1 GB peak); do not touch its processes or its lock
(`/home/user/strike-a-pose/data/smpl_queue.lock`). ONE tracked background Bash command
(`run_in_background: true`, `timeout: 7200000`):

    cd /home/user/sap-fp && mkdir -p runs && OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=/home/user/sap-fp/src /home/user/strike-a-pose/.venv/bin/python -m strike_a_pose.eval.cli fitted-prior --config configs/smpl_proc_v3/fitted_prior_027.yaml >> runs/fitted_prior_027.log 2>&1

Expected: ≈ 4 min data pass (51,200 PNGs, two encoders), ≈ 1 min per scored set (24 sets
incl. the real held-out set), EM ≈ 1–12 min per GMM; total 45–60 min; peak RSS ≈ 5.5 GB.
Recovery: exit 5 at preflight → wait for memory, rerun. Killed at the 2 h cap after
beta0.1-seed0 was written → rerun with `--only beta0.3` (a new run dir; the README cites
both). Exit 3 → stop; report the mismatches to the lead; nothing counts.

## Results (block C)

Read `runs/fitted-prior-027-smpl_proc_v3-*/fitted_prior.json`. Copy `config.yaml`,
`run_info.json`, `fitted_prior.json`, `samples_*.png` (never `.pt`) to
`docs/results/027-fitted-prior/<run dir name>/`. README tables, per checkpoint: one row per
set in `set_order` plus `real_heldout`, columns: count / 1024, %, fail area / components /
empty, nn_mse median, copy count, COPYING, unique_nn, and gain vs N0 with the 2 sd label
(`two_sd`). Then H1, G1, R1 (label, best set, gain, thresholds in counts), R2a–R2e, R3,
latent summary, GMM fit summary, run log (wall, peak RSS, threads, 026 running or not),
limits, expectation vs outcome, ELI5.
