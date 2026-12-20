# Tasks: Fitted latent prior diagnostic

Input: [spec.md](spec.md), [plan.md](plan.md).

Rules for every implementer: write the tests first, run them red and note it; then the code.
Work only in the worktree `/home/user/sap-fp` (branch `027-fitted-prior`). The main checkout
`/home/user/strike-a-pose` is read-only for you: never write, check out or commit there. Each
batch ends green with

    cd /home/user/sap-fp && /home/user/strike-a-pose/.venv/bin/ruff check .
    cd /home/user/sap-fp && /home/user/strike-a-pose/.venv/bin/ruff format --check .
    cd /home/user/sap-fp && PYTHONPATH=/home/user/sap-fp/src /home/user/strike-a-pose/.venv/bin/python -m pytest -q

(whole suite: 682 passed, 1 skipped at `5528474`; expect 682 + the new tests, 1 skipped). Never
`uv run`, `uv sync`, `uv lock` or `pip install` (no second environment, no dependency). Never
`git add -A`, never commit or push (the orchestrator commits). Never touch `assets/`, `data/`,
`runs/` of either checkout, `src/strike_a_pose/train/`, `src/strike_a_pose/eval/sample.py`,
`uv.lock`, `pyproject.toml`, existing configs, tests or campaign scripts. Touch only the files
the batch lists. No heavy compute: never run the real config, a training, a sample run or a
queue. House style: docstrings and comments cite "spec 027"; line length 100. Voice in chat:
caveman ultra (`/home/user/DomI/skills/caveman/SKILL.md`, section "Ultra level"); files in
normal English.

## Stage 0: design (orchestrator)

- [x] T001 spec.md (status paragraph, settled context, Q1–Q8, H1 / G1 / R1–R3 in counts,
  outcome lines, expectation, limits), plan.md, tasks.md. Checks at `5528474`:
  `git diff --quiet c5d962c HEAD -- src/strike_a_pose/train uv.lock pyproject.toml` exit 0;
  worktree import through `PYTHONPATH` verified; decoder bit-identical at 2 and 4 threads;
  EM init prototyped (k-means++ init recovers two clusters for 8 of 8 seeds).

## Block B: code and tests (implementer; FR-001..FR-007)

Files: `tests/test_fitted_prior.py` (new), `src/strike_a_pose/eval/fitted_prior_config.py`
(new), `src/strike_a_pose/eval/fitted_prior.py` (new), `src/strike_a_pose/eval/cli.py` (edit),
`configs/smpl_proc_v3/fitted_prior_027.yaml` (new), `configs/fitted_prior_fixture.yaml` (new).
Every name, signature, constant and file content is in plan.md; follow it exactly.

- [ ] T010 Tests first: `tests/test_fitted_prior.py`. Docstring
  `"""Fitted latent prior diagnostic (spec 027 FR-001..FR-007)."""`. Header as
  `tests/test_sample.py`: `ROOT = Path(__file__).parents[1]`, autouse `_cwd` fixture
  (`monkeypatch.chdir(ROOT)`), `CH = [16, 32, 64, 128, 256, 256]`, and a `_ckpt(path,
  variational, seed, latent_dim=64)` helper copied from `test_sample.py`. Helper
  `_cfg_file(tmp_path, checkpoints, **over)`: `d = load_config("configs/fitted_prior_fixture.yaml").to_dict()`,
  set `d["checkpoints"] = checkpoints`, apply `over`, write with `yaml.safe_dump` to
  `tmp_path / "fp.yaml"`, return the path. Helper `_sample_run(tmp_path, vae)`: run
  `main(["sample", "--config", "configs/sample_fixture.yaml", "--run-root", str(tmp_path / "s"),
  "--checkpoint", str(vae), "--reference-checkpoint", str(ae)])` with `ae = _ckpt(tmp_path /
  "ae.pt", False, 1)`, assert 0, return the single run dir. Constant
  `SHA = {"beta0.1-seed0": "f87defef941ccc0e4f120a53b1c2c660613143df9b91880efbc8b3c81be9129f",
  "beta0.3": "225085998ab38582ecd882b4760f256b115a9941eedde4d199f79deb5726b0ee"}`.
  Tests (exact names):
  1. `test_fit_gaussian_full_and_diag`: 20,000 points from N([3, −1], [[1, 0.9], [0.9, 1]])
     (generator seed 0). Full fit (reg 1e-9): mean within 0.05, `chol @ chol.T` within 0.05 of
     the covariance, dtype float64. Diagonal fit: off-diagonal of `chol` exactly 0 and
     `diag(chol)**2` equal to the full fit's covariance diagonal (rel 1e-9). `fit_gaussian(
     torch.zeros(5, 3), reg=0.25).chol` equals `0.5 * I` exactly.
  2. `test_fit_gaussian_extra_var`: with `extra_var = [0.5, 2.0]`, the two fits' covariances
     differ by `diag(extra_var)` (abs 1e-10).
  3. `test_sample_gaussian_affine`: `torch.equal(sample_gaussian(g, eps), (g.mean + eps.double()
     @ g.chol.T).float())`; dtype float32.
  4. `test_em_recovers_two_clusters` (parametrized over `seed` in 0..4): 400 points each at
     (−5, 0) and (5, 0), sd 0.5 (data generator seed 0); `fit_gmm(x, 2, seed, 1e-6, 100,
     1e-6)`; means sorted by x within 0.15 of the truth, weights within 0.02 of 0.5, each
     covariance within 0.06 of 0.25·I, `converged` True.
  5. `test_em_deterministic_under_seed`: two fits with the same seed: `torch.equal` on weights,
     means, chols; equal `mean_log_likelihood` tuples.
  6. `test_em_log_likelihood_nondecreasing`: on test 4's data (seed 0, tol 0, max_iter 15):
     every step ≥ the previous − 1e-9; `n_iter == 15`, `converged` False.
  7. `test_fit_gmm_rejects_bad_k`: k = 0 and k = N + 1 raise `ValueError`.
  8. `test_gmm_log_prob_matches_torch`: K = 1 GMM from a `fit_gaussian` fit: `gmm_log_prob`
     equals `torch.distributions.MultivariateNormal(mean, scale_tril=chol).log_prob(x)` (abs
     1e-10).
  9. `test_sample_gmm`: hand-made K = 2 GMM (weights [0.25, 0.75], means (−10, 0) and (10, 0),
     identity chols), 4,000 eps: share of component 1 within 0.03 of 0.75; `z[i] == means[comp[i]]
     + eps[i]` (abs 1e-5); same seed → equal `comp`; dtype float32.
  10. `test_kmeans_assign_deterministic`: same seed twice → equal labels; labels in [0, k).
  11. `test_score_full_matches_score_set`: random 6 images of 8 × 8 (some blobs), random uint8
      train [10, 64], lo 5, hi 40, threshold 0.5: record and indices equal `score_set`'s;
      the MSE equals `nn_mse`'s.
  12. `test_copy_rules`: `copy_threshold(torch.arange(101.0), 0.05) == 5.0`;
      `copy_flag_count(1024, 0.05, 2.0) == 103`; `copy_flag_count(8, 0.05, 2.0) == 1`;
      `extend_record` on a 4-sample record (one area fail), mse [0.1, 0.2, 0.3, 0.4], idx
      [3, 3, 1, 2], threshold 0.25, flag 2 → valid 3, copy_count 2, copying True, unique_nn 3.
  13. `test_harness_check`: an expected dict shaped like the committed beta0.1-seed0
      `samples.json` (prior n 1024, valid_fraction 0.206055, fails 0 / 214 / 599,
      foreground_px_mean 3470.01; recon_val 0.774414, 0 / 231 / 0, 4256.72; area bounds
      [2642.0, 4662.0]; sha "ab") and a matching `got` (valid 211 / 793, foreground 3470.0123
      / 4256.7201) → pass. Each single change fails and names the key: prior fail_area 215,
      prior valid 212, recon_val foreground 4256.9, area bounds [2642.0, 4663.0], sha "cd".
  14. `test_holes_verdict_boundaries`: fitted = ("diag", "full", "full_agg", "gmm10",
      "gmm50"), others at 200, n 1024. n0 211: gmm50 251 → "NOT CONFIRMED", 252 → "WEAK",
      290 → "WEAK", 291 → "CONFIRMED" (best "gmm50", gain 80, test "HELPS"). n0 375: 415 /
      416 / 454 / 455 → NOT CONFIRMED / WEAK / WEAK / CONFIRMED. gmm50 at 400 but COPYING
      (guard valid) → best is another set, "NOT CONFIRMED". All COPYING → "NO ELIGIBLE
      SAMPLER". Guard void with gmm50 400 COPYING → "CONFIRMED (copy guard void)". Tie between
      diag and full at 300 → best "diag".
  15. `test_readings_and_beta`: hand-made counts give each R2a–R2d label (both directions and
      "no clear difference" at 39 counts); R2e = (best − n0) / (recon_train − n0) and None when
      recon_train ≤ n0. `beta_reading(100, 60)` "higher β leaves less to gain", `(60, 100)`
      "… more …", `(100, 61)` "no clear difference", `(None, 3)` None.
  16. `test_latent_summary`: mu with per-dimension variances [0, 4] (population), logvar zeros
      → `sigma2_mean == 1.0`, `active_dims == 1`, `mu_var_max == 4.0`.
  17. `test_train_pass_matches_sample_arrays`: fixture train split, a fixture VAE: `train_u8`
      and `areas` equal `sample._train_arrays(ds, 4)` (`torch.equal`); `mu` equals the
      concatenated `model.encode` of the same batches (`torch.equal`).
  18. `test_config_validation`: fixture config loads; `to_dict` round-trips through
      `config_from_dict`; `with_overrides(threads=3).threads == 3`. Each raises
      `ConfigError`: unknown key; `checkpoints: []`; duplicate checkpoint names; a checkpoint
      without `expected_sample_run`; `temperatures: [1.0]`; `temperatures: [0.7, 0.7]`;
      `gmm_components: [0]`; `heldout_split: train`; `threads: 0`; `copy_quantile: 0.6`;
      `reg_covar: 0`; `n_samples: true`.
  19. `test_real_config_027`: `configs/smpl_proc_v3/fitted_prior_027.yaml` loads with every
      value of plan.md "Configs" (names `("beta0.1-seed0", "beta0.3")`, temperatures (0.85,
      0.7), gmm (10, 50), seeds 0 / 0, n 1024 / 1024, batch 256, threads 2, heldout "val",
      iou 0.075, reg 1e-4, tol 1e-3, max_iter 100, copy 0.05 / 2.0, limits 8000 / 7000, the
      absolute dataset dir, `split_file == "splits/smpl_proc_v3.json"`). Per checkpoint: the
      `expected_sample_run` folder exists in the repo; its `samples.json` checkpoint sha equals
      `SHA[name]`; `cfg checkpoint` ends with the record's checkpoint path; its prior count
      (`round(valid_fraction * n)`) is 211 / 375; its `config.yaml` has seed 0, n_samples 1024,
      n_recon 1024, batch_size 256, recon_split "val", iou_threshold 0.075.
  20. `test_fixture_end_to_end`: `vae = _ckpt(…, True, 0)`; `srun = _sample_run(tmp_path, vae)`;
      `main(["fitted-prior", "--config", str(_cfg_file(tmp_path, [{"name": "vae-fixture",
      "checkpoint": str(vae), "expected_sample_run": str(srun)}])), "--run-root",
      str(tmp_path / "fp")])` returns 0; one run dir holding exactly `config.yaml`,
      `fitted_prior.json`, `run_info.json`, `samples_vae-fixture.png`. In the record:
      `complete` True; harness pass True; set names == `set_order(cfg)` + `real_heldout`;
      each set's `valid + fail_empty + fail_area + fail_components == n`; n 8 for the sampled
      sets, 4 for `recon_val` and `real_heldout`; the verdict label is in `LABELS`;
      `fits["gmm2"]["n_iter"] >= 1`; `run_info.json` status "complete";
      `torch.get_num_threads()` equals its value before the call. A second run into another
      root gives equal `sets` and `fits` (determinism).
  21. `test_harness_mismatch_stops`: copy the fixture sample run dir to `tmp_path / "bad"`,
      add 1 to `sets.vae_prior.fail_area` in its `samples.json`; the CLI returns 3; the one run
      dir's `fitted_prior.json` has harness pass False, a mismatch naming `prior.fail_area`,
      and only the sets `prior` and `recon_val`; `run_info.json` status "harness_mismatch".
  22. `test_refusals`: an expected run of another checkpoint (sample run of `_ckpt(…, True,
      5)`) → exit 2, no run dir; a plain-AE checkpoint → exit 2; `--only nosuch` → exit 2;
      `monkeypatch.setattr(fitted_prior, "available_mb", lambda: 10.0)` with
      `min_available_mb: 7000` → exit 5, no run dir.
  23. `test_memory_guard_partial_record`: `monkeypatch.setattr(fitted_prior, "peak_rss_mb",
      lambda: 1e9)` with a passing harness → exit 5; the run dir exists with `run_info.json`
      status "memory_guard" and `complete` False.
  24. `test_training_code_untouched`: `subprocess.run(["git", "diff", "--quiet", "c5d962c",
      "--", "src/strike_a_pose/train", "uv.lock", "pyproject.toml"])` returncode 0 (skip with
      `pytest.skip` when `git rev-parse --verify c5d962c^{commit}` fails).
  Run `PYTHONPATH=/home/user/sap-fp/src /home/user/strike-a-pose/.venv/bin/python -m pytest -q
  tests/test_fitted_prior.py` → red (import errors). Note the result in the hand-back.
- [ ] T011 `src/strike_a_pose/eval/fitted_prior_config.py` per plan.md "Config module".
- [ ] T012 `src/strike_a_pose/eval/fitted_prior.py` per plan.md "Module" (every function,
  constant and record key as written there; `run_fitted_prior` steps 1–10 in that order).
- [ ] T013 `src/strike_a_pose/eval/cli.py`: the `fitted-prior` subcommand and `_fitted_prior`
  per plan.md "CLI". No other change to the file.
- [ ] T014 The two configs, byte for byte as plan.md "Configs".
- [ ] T015 Green: the three commands above, plus
  `git -C /home/user/sap-fp diff --quiet c5d962c -- src/strike_a_pose/train uv.lock pyproject.toml`
  (exit 0) and the import check of plan.md "Environment". Hand back: files written, red result
  from T010, final pass count, wall time of `tests/test_fitted_prior.py`, and any line of
  plan.md you could not follow exactly (do not improvise: ask).

## Block C: run and write-up (lead's run agent, one owner)

- [ ] C001 Preflight: worktree `git status --short` empty at the commit with block B;
  `git diff --quiet c5d962c HEAD -- src/strike_a_pose/train uv.lock pyproject.toml` exit 0;
  import check prints a `/home/user/sap-fp/src` path; `free -m` available ≥ 7,000 MB; both
  checkpoints exist and `sha256sum` matches spec "Settled context"; note whether a
  `strike-a-pose-train` process (slice 026) is running (`ps -eo pid,lstart,rss,cmd`); never
  stop it.
- [ ] C002 The run per plan.md "Run": ONE tracked background command, timeout 7200000. Wait for
  the notification (no foreground sleep; one short Monitor on `runs/fitted_prior_027.log` to
  see the harness lines pass is enough). Exit 3 → stop and report the mismatches to the lead.
  Exit 5 at preflight → wait for memory, relaunch once. Cap reached after beta0.1-seed0 was
  written → one more task with `--only beta0.3`. At most two tasks.
- [ ] C003 Copy the records per plan.md "Results" to `docs/results/027-fitted-prior/` (never
  `.pt`). Print every set of both checkpoints and the H1, G1, R1, R2, R3 values; keep the
  output for the README.
- [ ] C004 `docs/results/027-fitted-prior/README.md`: first line the descriptive-only status
  (the 021 goal stays PARTIAL final); verdict line (R1 per checkpoint); tables per plan.md
  "Results"; H1 / G1 / R1 / R2 / R3 applied mechanically with numbers; latent and fit
  summary; run log (wall, peak RSS, threads, whether 026 trained at the same time); limits
  (spec "Limits"); expectation vs outcome; the outcome line of spec "What each outcome
  means" for the label that fired; **ELI5**.
- [ ] C005 `specs/roadmap.md`: one dated bullet after the last slice bullet (slice, checkpoints,
  N0 vs best fitted count, R1 label per checkpoint, R3, results path; "descriptive only").
  `docs/reference/results-ledger.md`: a "Fitted latent prior (027)" paragraph under the
  10-epoch table (per checkpoint: N0, each fitted count, ceiling, R1 label), and a regularity
  bullet only if R1 is CONFIRMED for beta0.1-seed0. `docs/HANDOFF-2026-12-10.md`: section
  "6c. After 027" (5–8 lines: what ran, labels, wall and peak RSS next to 026, that it ran
  from the worktree with the main `.venv`).
- [ ] C006 `git status --short` lists no `assets/`, `runs/` or `data/` path; hand back for the
  commit (message `027: results (R1 <label> at beta 0.1 seed 0, best <set> <count>/1024 vs 211)`).
