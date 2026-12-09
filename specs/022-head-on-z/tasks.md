# Tasks: Head on z

Input: [spec.md](spec.md), [plan.md](plan.md), [research.md](research.md),
[data-model.md](data-model.md). Rules for every implementer: tests first, run them red and note
the red result in your report; then code; each batch ends green with
`uv run --locked ruff check .`, `uv run --locked ruff format --check .`,
`uv run --locked pytest -q` (whole suite). Never `uv sync`, never add a dependency, never
`git add -A`, never commit or push (the lead commits). Never commit or copy
`assets/smpl/SMPL_NEUTRAL.npz`. Never touch `data/`, `assets/`, `runs/` (a dataset
regeneration runs in `data/`). No heavy compute: fixture runs only (`configs/ae_fixture.yaml`,
`tests/fixtures/smpl_fixture`); never start a v3 training, baseline, probe, sample or round
trip. Python 3.11 syntax. Touch only the files your batch lists; never edit `README.md`,
`docs/HANDOFF.md`, `specs/roadmap.md`, `models/*`, any committed config or campaign script.
House style: docstrings / comments cite "spec 022 FR-xxx".

## Stage 0 — design (lead)

- [x] T001 spec.md (decisions D1–D8 as Q1–Q10), plan.md, research.md, data-model.md,
  tasks.md; three configs, queue script, roadmap bullet.

## Batch B1 — `pose_input` (FR-001..FR-004)

Files: `src/strike_a_pose/train/config.py`, `src/strike_a_pose/train/objective.py`,
`src/strike_a_pose/train/trainer.py`, `tests/test_train_head_on_z.py` (new),
`tests/test_train_variants.py`, `tests/test_train_config.py`.

- [x] T010 Tests (red first), new `tests/test_train_head_on_z.py`, module docstring
  `"""Pose head on the sampled z (spec 022 FR-001..FR-004)."""`. Copy verbatim from
  `tests/test_train_vae_pose.py`: the imports (add `import yaml`), `ROOT`, `CFG`, `FIXTURE`,
  `SPLIT`, `SMALL`, `VAE`, `_cwd`, `train_images`, `_cfg`, `varied`, `_rows`, `_metrics`,
  `_setup`, `_image_hw`; import `LEGACY_VALUES` and `TrainConfig` from
  `strike_a_pose.train.config`. Add `BASE = {"dataset_dir": "d", "split_file": "s"}` and
  `HEADZ = {**VAE, "pose_weight": 0.03, "pose_input": "z"}`.
  - `_train_epoch_pre_022(...)`: a verbatim copy of today's `trainer.train_epoch` (commit
    9a2f802, `src/strike_a_pose/train/trainer.py` lines 136–205, signature to the `return`
    dict) with only the name changed. Comment above it: `# frozen pre-022 loop (spec 022
    FR-003); never edit`.
  - `test_train_epoch_matches_pre_022(train_images, variational, objective_kw, with_pose)`:
    body = `test_train_epoch_matches_pre_021`'s with `_train_epoch_pre_022`; parametrize
    `(False, {}, False)`, `(True, {"beta": 0.1}, False)`, `(False, {"pose_weight": 0.03},
    True)`, `(False, {"gradient_weight": 0.5, "pose_weight": 0.03}, True)`, `(False,
    {"mask_weight": 4.0}, False)`, `(True, {"beta": 0.1, "pose_weight": 0.03}, True)`,
    `(True, {"beta": 0.1, "gradient_weight": 0.5}, False)`, `(True, {"beta": 0.1,
    "gradient_weight": 0.5, "pose_weight": 0.03}, True)`, `(True, {"beta": 0.1,
    "pose_weight": 0.03, "pose_input": "mu"}, True)`. Asserts as 021: returned dicts equal,
    `torch.equal` on every model and head state-dict tensor.
  - `test_pose_input_default_and_legacy()`: `TrainConfig("d", "s").pose_input == "mu"`;
    `LEGACY_VALUES["pose_input"] == "mu"`; `Objective().pose_input == "mu"`;
    `Objective.from_config(load_config(CFG).with_overrides(**HEADZ)).pose_input == "z"`;
    `config_from_dict({**BASE, **HEADZ}).pose_input == "z"`.
  - `test_pose_input_invalid(kw, match)` parametrized, each `pytest.raises(ConfigError,
    match=match)` on `config_from_dict({**BASE, **kw})`:
    `({"pose_input": "z"}, "pose_input: 'z' needs variational")`,
    `({**VAE, "pose_input": "z"}, "pose_input: 'z' needs pose_weight")`,
    `({**VAE, "pose_weight": 0.03, "pose_input": "sigma"}, r"pose_input: one of \['mu', 'z'\]")`,
    `({"pose_input": 1}, "pose_input: must be a non-empty string")`,
    `({"pose_input": ""}, "pose_input: must be a non-empty string")`.
  - `test_head_on_z_reads_decoder_z(train_images, monkeypatch)`: as
    `test_vae_pose_head_reads_mu` (Spy head, one batch of size n, seed 0), but
    `fake_reparameterize` records `mu` in `mus` and its return `out = mu + 100.0` in `zs`;
    also wrap the decoder input: `orig = m.decode; m.decode = lambda z: (dec_in.append(
    z.detach().clone()), orig(z))[1]`; objective `Objective(beta=0.1, pose_weight=0.03,
    pose_input="z")`. Assert `len(seen_in) == len(zs) == len(dec_in) == 1`,
    `torch.equal(seen_in[0], zs[0])`, `torch.equal(dec_in[0], zs[0])`,
    `not torch.equal(seen_in[0], mus[0])`.
  - `test_head_on_z_gradient_reaches_logvar(train_images)`: n = images, targets
    `torch.randn(n, 72, generator=torch.Generator().manual_seed(3))`, active all True. For
    `pi in ("mu", "z")`: `m, hp, _ = _setup(True, True, image_size)`; `opt =
    torch.optim.SGD([*m.parameters(), *hp[0].parameters()], lr=0.0)`; `torch.manual_seed(5)`;
    `train_epoch(m, opt, train_images, n, torch.Generator().manual_seed(1),
    objective=Objective(beta=0.1, pose_weight=0.03, pose_input=pi), pose=PoseBatch(hp[0],
    targets, active))`; keep `{k: p.grad.clone() for k, p in m.named_parameters()}`. Assert
    every `decoder.*` grad is `torch.equal` between the two (the decoder sees the same z), and
    `not torch.equal(g["mu"]["logvar.weight"], g["z"]["logvar.weight"])` (the head's
    gradient now reaches logvar).
  - `test_head_on_z_run_records(tmp_path, varied)`: `d = run_training(_cfg(tmp_path, "a",
    **HEADZ))`; every row: `train_kl`, `train_pose` finite > 0, `train_grad == ""`,
    `float(train_loss) == pytest.approx(float(train_recon) + 0.1 * kl / _image_hw() + 0.03 *
    pose, rel=1e-6)`; `m = _metrics(d)`: `m["training"]["objective"]["pose_input"] == "z"`,
    `m["pose_head"]["pose_input"] == "z"`, `m["pose_head"]["pose_weight"] == 0.03`,
    `math.isfinite(m["splits"]["val"]["pose_head"]["mpjpe_mm"])`;
    `yaml.safe_load((d / "config.yaml").read_text())["pose_input"] == "z"`; `"pose_head" in
    torch.load(d / "best.pt")`; `load_checkpoint(d / "best.pt")[0].variational is True`.
  - `test_head_on_mu_records_and_differs(tmp_path, varied)`: `a = run_training(_cfg(tmp_path,
    "mu", **VAE, pose_weight=0.03))`, `b = run_training(_cfg(tmp_path, "z", **HEADZ))`;
    `_metrics(a)["training"]["objective"]["pose_input"] == "mu"`,
    `_metrics(a)["pose_head"]["pose_input"] == "mu"`;
    `[r["train_pose"] for r in _rows(a)] != [r["train_pose"] for r in _rows(b)]`.
  - `test_head_on_z_run_repeats(tmp_path, varied)` and
    `test_head_on_z_resume_equals_uninterrupted(tmp_path, varied)`: bodies of
    `test_vae_pose_run_repeats` / `test_vae_pose_resume_equals_uninterrupted` with `**HEADZ`
    in place of `**VAE, pose_weight=0.03`.
  - `test_pre_022_run_dir_resumes(tmp_path)`: body of
    `tests/test_train_pose.py::test_pre_018_run_dir_resumes` with `pose_input` in place of
    `pose_weight` (delete it from `config.yaml` and from `ck["config"]`; no history change).
- [x] T011 `tests/test_train_variants.py::test_regularized_run_repeats_and_records`: add
  `"pose_input": "mu",` to the expected objective dict (after `"gradient_weight": 0.0,`) and
  the comment `# 018, 020, 022`. `tests/test_train_config.py::test_shipped_configs_load`: add
  `"smpl_proc_v3/ae_l128_vae_beta0.1_pose_l0.03_headz.yaml"` after the V1 entry.
- [x] T012 Implement per data-model.md: config (`POSE_INPUTS`, field, legacy value, `_STRS`,
  three checks), `Objective.pose_input` + `from_config`, the two-line pose block and docstring
  of `train_epoch`, `"pose_input": cfg.pose_input` in the `pose_head` record. No other change
  (no history column, no `METRICS_VERSION` / `TRAIN_VERSION` bump). `tests/
  test_train_vae_pose.py` must stay green unchanged.

## Batch B2 — report flags (FR-007)

Files: `src/strike_a_pose/eval/generative.py`, `scripts/generative.py`,
`tests/test_generative.py` (append; do not change existing tests). Independent of B1.

- [x] T020 Tests (red first), appended to `tests/test_generative.py` (import `EXHAUSTED`,
  `GENERATIVE_VERSION`, `OPERATOR_STEP`, `STEPS` in the existing import block):
  - `test_version_and_steps()`: `GENERATIVE_VERSION == 2`; `STEPS == ("head on z",
    "beta 0.03", "capacity or beta (operator)")`; `OPERATOR_STEP == "capacity or beta
    (operator)"`; `EXHAUSTED == "operator decision"`.
  - `test_tried_valid()`: `c = axis_checks(_e(valid=0.416016), L2, S)`;
    `goal_verdict(c) == ("PARTIAL", ["valid"], "head on z")`;
    `goal_verdict(c, ("head on z",)) == ("PARTIAL", ["valid"], "capacity or beta (operator)")`;
    `goal_verdict(c, ("head on z", "capacity or beta (operator)")) == ("PARTIAL", ["valid"],
    "operator decision")`.
  - `test_tried_pose()`: `c = axis_checks(_e(head=(81.0, 81.0)), L2, S)`;
    `goal_verdict(c, ("head on z",)) == ("PARTIAL", ["pose"], "beta 0.03")`;
    `goal_verdict(c, ("beta 0.03",)) == ("PARTIAL", ["pose"], "operator decision")`.
  - `test_tried_all_fail_order()`: `e = _e(head=(90.0, 90.0), mse=(0.0019, 0.0019),
    valid=0.3, plaus=0.4, ctrl=0.4)`, `c = axis_checks(e, L2, S)`; with `("head on z",)` →
    `("PARTIAL", ["pose", "pixel", "valid", "margin"], "capacity or beta (operator); beta
    0.03")`; with `("head on z", "beta 0.03")` → next `"capacity or beta (operator);
    operator decision"`; with all three `STEPS` → next `"operator decision"`.
  - `test_tried_ignored_when_met_or_incomplete()`: `goal_verdict(axis_checks(_e(), L2, S),
    ("head on z",)) == ("GOAL-MET", [], "")`; `goal_verdict(axis_checks(_e(valid=None), L2,
    S), ("head on z",)) == ("INCOMPLETE", ["valid"], "")`.
  - `test_tried_unknown()`: `pytest.raises(ValueError, match="unknown step")` on
    `goal_verdict(axis_checks(_e(), L2, S), ("bogus",))`.
  - `test_cli_report_reproduces_021(tmp_path)`: run `_cli` with the 021 report arguments on
    the committed copies (paths exactly as plan.md "Reference records": V1 → `--v1`, V2 →
    `--v2`, two `--l2`, three `--r0`, `--extra R2b-v3 …`, `--split both`, `--json
    tmp_path / "v.json"`); `returncode == 0`; `p.stdout == (ROOT /
    "docs/results/021-generative-pose-vae/generative.md").read_text()`; `(tmp_path /
    "v.json").read_bytes() == (ROOT / "docs/results/021-generative-pose-vae/verdict.json")
    .read_bytes()` (verified by the lead 2026-12-02 with today's code).
  - `test_cli_names_versus_tried(tmp_path)`: `t1, t2, s, r = _files(tmp_path)`; `low =
    _write(tmp_path / "low", {"sets": {"vae_prior": {"valid_fraction": 0.416016, "n":
    1024}}})`; args `["report", "--v1", t1, low, r, "--v2", t1, s, r, "--names", "V3", "V2",
    "--l2", t1, "--l2", t2, "--r0", t2, "--extra", "V1", t1, low, r, "--versus", "V1",
    "--tried", "head on z", "--split", "both", "--json", out]`; returncode 0;
    `"| V3 | 67.0 |" in p.stdout`; lines include exactly
    `"V2 vs V3 prior: HURTS (diff -0.174, sd 0.022)"` and
    `"V3 vs V1 prior: NO-DIFFERENCE (diff +0.000, sd 0.022)"`, in that order, immediately
    before the last line; last line `"VERDICT PARTIAL failing=valid next=capacity or beta
    (operator)"`. JSON: `generative_version == 2`, `names == ["V3", "V2"]`,
    `tried == ["head on z"]`, `versus["V1"]["label"] == "NO-DIFFERENCE"`,
    `versus["V1"]["diff"] == 0.0`, `versus["V1"]["sd"] == pytest.approx(0.0217831414,
    abs=1e-9)`, `compare["label"] == "HURTS"`, `compare["diff"] == pytest.approx(-0.173828,
    abs=1e-12)`, `compare["sd"] == pytest.approx(0.0217602962, abs=1e-9)`,
    `list(j) == ["generative_version", "verdict", "failing", "next", "checks",
    "goal_line_pixel", "compare", "names", "versus", "tried", "entries"]`,
    `set(j["entries"]) == {"V3", "V2", "V1"}`. Same args without `--tried` → last line
    `"VERDICT PARTIAL failing=valid next=head on z"`.
  - `test_cli_new_flag_errors(tmp_path)`: with `_files`: `--versus nope` (no extra named
    nope) → returncode 2, `"nope" in stderr`, `stdout == ""`; `--extra V1 t1 s r` without
    `--names` (collides with the default V1) → returncode 2, `"duplicate" in stderr`;
    `--tried bogus` → returncode 2 (argparse).
- [x] T021 Implement per data-model.md (constants, `goal_verdict(checks, tried=())`, script
  flags, line formats, conditional JSON version and keys). Update the module docstrings and
  the script usage block (`[--names A B] [--versus NAME ...] [--tried STEP ...]`). Existing
  tests unchanged and green, including `test_cli_report` (`generative_version == 1`).

## Batch B3 — validation of lead files (FR-005, FR-006, FR-008)

Files: `tests/test_headz022_files.py` (new). Independent of B2; needs B1 (the `pose_input`
field).

- [x] T030 `tests/test_headz022_files.py` (`ROOT`, `V3 = "configs/smpl_proc_v3/"`, autouse
  `_cwd` chdir to ROOT; loaders `strike_a_pose.train.config.load_config`,
  `strike_a_pose.eval.sample_config.load_config`,
  `strike_a_pose.eval.roundtrip_config.load_config`, `strike_a_pose.eval.probe_config.
  load_config`):
  - `test_headz_train_config()`: `load_config(V3 + "ae_l128_vae_beta0.1_pose_l0.03_headz.yaml")
    == dataclasses.replace(load_config(V3 + "ae_l128_vae_beta0.1_pose_l0.03.yaml"),
    run_name="ae-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3", pose_input="z")`; its
    `seed == 0`, `latent_dim == 128`, `beta == 0.1`, `pose_weight == 0.03`.
  - `test_headz_sample_config()`: new `a` = sample loader on
    `sample_l128_vae_beta0.1_pose_l0.03_headz.yaml`, old `b` on
    `sample_l128_vae_beta0.1_pose_l0.03.yaml`; `a.reference_checkpoint is None`,
    `(a.n_samples, a.seed, a.recon_split) == (1024, 0, "val")`, `a.run_name ==
    "sample-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3"`, and
    `dataclasses.replace(a, run_name=b.run_name, checkpoint=b.checkpoint,
    reference_checkpoint=b.reference_checkpoint) == b`.
  - `test_headz_roundtrip_config()`: same pattern for
    `roundtrip_l128_vae_beta0.1_pose_l0.03_headz.yaml` vs the V1 file: `run_name ==
    "roundtrip-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3"`, `control is True`, and
    `replace(a, run_name=…, sample_run=…, probe_run=…) == b`.
  - `test_probe_config_loads()`: probe loader on `V3 + "probe.yaml"` loads.
  - `test_headz_queue()`: `q = ROOT / "docs/campaign-scripts/headz022_queue.sh"`;
    `subprocess.run(["sh", "-n", q]).returncode == 0`; `text.count("QUEUE_DONE") == 1` and it
    is in the last non-empty line; contains `"data/smpl_queue.lock"`,
    `"d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7"`,
    `"data/headz022_anchor.ok"`; does not contain `"--reference-checkpoint"`; every
    `configs/smpl_proc_v3/<name>.yaml` it names (regex `\$c/([\w.]+\.yaml)`) exists; the
    content hash equals `json.load(open("splits/smpl_proc_v3.json"))
    ["manifest_content_sha256"]`.

## Stage 4 — campaign and results (lead / helper, after B1–B3 merged green)

- [x] C001 Environment anchor (helper; FR-009; spec Q10). Only after the background
  regeneration printed its end and `data/generated/smpl_proc_v3/manifest.json` has
  `"complete": true`, and no queue holds `data/smpl_queue.lock`:
  1. `uv run --locked strike-a-pose-eval baseline --config configs/smpl_proc_v3/baselines.yaml`
     (≈ 2 min, ≈ 3.8 GB; prints `wrote runs/baselines-smpl_proc_v3-<ts>`; a content-hash
     mismatch fails here with "split file … does not fit dataset" → stop, report).
  2. Compare with `uv run --locked python -c` running: `new` = that run dir, `ref =
     "docs/results/smpl-campaign-015/baselines-smpl_proc_v3-20261023T004719Z"`; `a, b` = the
     `"splits"` of both `metrics.json`; `ca, cb` = `run_info.json["dataset"]
     ["checksums_sha256"]` of both; print every leaf path whose values differ; exit 0 iff
     `a == b`.
  3. Exit 0 → write `data/headz022_anchor.ok` with one line `ANCHOR_OK <UTC ISO time> <new>
     splits_equal=True checksums_equal=<ca == cb>`. Exit 1 → do not write it; stop and report
     the differing leaves to the lead (expected values are the committed ones, recorded to 6
     significant digits; e.g. val `mean_image.image_mse` 0.0140585, val
     `pose.pca_k16.mpjpe_mm` 35.0497, test `pose.mean_pose.mpjpe_mm` 252.856).
  Done 2026-12-02: all 98 recorded values reproduced (new `boundary_f1` key absent from the
  2026-10-23 record, ruled a pass), checksums equal; `data/headz022_anchor.ok` written.
- [x] C002 ~~Run the queue as plan.md "Campaign" (≈ 7.1 h).~~ **ABANDONED** 2026-12-02 at
  epoch 4 of 60 (the container reboots when the session idles; run
  `ae-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3-20261202T110203Z` kept on disk, not
  reported). Superseded by amendment-short.md: `headz022s_queue.sh` ran to `QUEUE_DONE`
  2026-12-02 23:26 UTC (V3-short, V1-short, both sampled). Terminal lines: `QUEUE_DONE`,
  `QUEUE_INCOMPLETE …`, `MEMORY_STOP …`.
- [x] C003 (done in short form per amendment-short.md: short-run records, no probe / round
  trip / generative report; README verdict HURTS) After `QUEUE_DONE`: copy the V3 records to `docs/results/022-head-on-z/` (file list
  in plan.md), run the plan.md report command from the copies (`| tee generative.md`), write
  `docs/results/022-head-on-z/README.md` (verdict line and table, V3 vs V1 and V3 vs V2 with
  their labels, research R6 diagnostic: last-row `train_kl` / `train_pose` of V3 vs V1 237.52 /
  0.02571, anchor result incl. `checksums_equal`), roadmap bullet.

## Analyze (lead, 2026-12-02)

- A1 Coverage: FR-001..FR-004 → B1 T010–T012; FR-005/006/008 → T001 + B3 T030; FR-007 → B2;
  FR-009 → C001; FR-010 → T001 / C003. No gap.
- A2 Constants agree across spec / research / data-model / tasks / configs: β 0.1, λ 0.03,
  latent 128, seed 0, n 1024, 80 mm, ×1.05, 0.56, 13 points, 2 sd; V1 426 / 1024, V2
  471 / 1024; HELPS ≥ 471, HURTS ≤ 381 (vs V1); content hash d3cc3594….
- A3 Bitwise: T010's frozen-loop test covers the 021 combinations incl. VAE + head on μ and
  VAE + grad; `pose_input: "mu"` passes the same tensor. 021's own frozen-loop test stays.
- A4 Byte compatibility: 021 report reproduced from `docs/results/` copies (lead ran it
  2026-12-02: identical `generative.md` and `verdict.json`); T020 makes it a test.
- A5 Globs: `latest ae-l128-vae-beta0.1-pose-l0.03-headz-smpl_proc_v3` matches only V3
  (`runs/<prefix>-2026*`); `sample-…-headz-…` and `roundtrip-…-headz-…` prefixes are new;
  watchdog's `runs/ae-*smpl_proc_*` sees V3. `runs/` starts empty.
- A6 Record keys (research R3): existing pattern (all `Objective` fields) followed, so new
  default records gain `pose_input: "mu"`; one test dict updated (T011).
- A7 Budget ≈ 7.1 h measured on V1's runs (research R8); one train run, no inter-run gate.
