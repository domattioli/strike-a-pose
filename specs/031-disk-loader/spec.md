# Feature Specification: Disk loader for the train images

**Feature Branch**: `031-disk-loader` (stacked on `030-long-run-v4` at `193c012`)
**Created**: 2026-12-21
**Status**: Design by the slice designer; scope fixed by the operator 2026-12-21 (the 030 row that
fired, "HORIZON_HELPS + GAP_WIDENS: loader change, then v5 superset", answered "Loader, then more
poses"); rulings on the designer doubts pending (lead review). Every rule below is pre-registered
before any result.
**Input**: 030 decision row: a v5 superset (25,600 train poses, 204,800 images) needs 9,600 MiB
(10.07 GB) of uint8 train images held in memory, beyond this machine's safe range (4 cores,
15,555 MB available idle, no swap). P48 on 102,400 images peaked at 7,593.2 MB RSS (P24 7,436.6
MB); P48's mean epoch was 697.75 s, P24's 722.11 s. This slice changes only how the train images
are held. The v5 superset is the next slice (032) and is not designed here.

## Question

Can training read its train images per batch from disk, with P24's record reproduced exactly, at
an epoch time and a memory peak that make a 204,800-image run fit this container?

## What is measured

1. **Loader equivalence (the gate).** Run L = P24's config (arm D recipe on `smpl_proc_v4`, 15
   epochs = 24,000 steps, seed 0, final weights, train fit scored) with one added key,
   `train_images: disk`, and run name `ae-l128-direct-p24disk-smpl_proc_v4`. Its records are
   compared with P24's committed record
   (`docs/results/029-more-poses/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z/`): test
   **58.1753**, val **59.9739**, train fit **48.9917** mm, the whole `metrics.json`, every
   `history.csv` column except `epoch_s`, and (while P24's checkpoint is still in `runs/`) the
   final weights.
2. **Pre-gates on real data before the 3 h run** (one epoch each, the 24,000-step cosine kept):
   - R1: the default (in-memory) path at the new code, P24's config with run name
     `ae-l128-direct-p24mem1-smpl_proc_v4`, stopped after epoch 1; its `history.csv` row 1 against
     P24's row 1.
   - L1: epoch 1 of run L itself (stopped after epoch 1, then resumed to 15 epochs by the queue);
     its row 1 against P24's row 1.
3. **What 032 needs**: L's mean `epoch_s` (against P24's 722.11 s), L's peak RSS, the pack time
   per session, and a read probe P1 on a 204,800-row file (the v5 train size): time of one
   epoch's worth of random batch reads with the page cache dropped (cold) and again (warm). From
   these, a projected peak RSS and epoch time for 204,800 train images.

## Allowed comparisons (fixed now)

- **L vs P24: an identity check, not an experiment.** Same config, data, split, seed,
  initialisation, horizon and code path except where the train images live. No margin applies
  except the fallback band U.
- **R1 and L1 row 1 vs P24 row 1**: identity checks at the same 24,000-step cosine (row 1 of a
  15-epoch run); never a performance comparison.
- **L's epoch time vs P24's**: same machine type, different sessions; descriptive except for the
  pre-registered speed rule below.
- **Never against a 10-epoch (8,000-step) number** (standing rule). Nothing in this slice enters
  the performance ledger as a new arm; L, if exact, is P24 again.

## Settled context (verified 2026-12-21, read-only)

- **Data in hand.** `data/generated/smpl_proc_v4` is complete (115,200 samples, 345,600 files:
  per sample one 8-bit grayscale PNG 256 × 192, one mask PNG, one labels JSON). Its raw
  `manifest.json` SHA-256 `ef5f74b8…c08d` and its `checksums.json` SHA-256 `1ef459d2…3ca49` equal
  P24's `run_info.json` `dataset.manifest_sha256` and `dataset.checksums_sha256`.
  `splits/smpl_proc_v4.json` is committed (SHA-256 `f5a7ab6d…3253`, P24's). Disk: 47,489 MB free.
- **P24's checkpoint is present** (`runs/ae-l128-direct-p24-smpl_proc_v4-20261220T155809Z/checkpoint.pt`,
  ephemeral). P24 ran in two sessions (start epochs 1 and 7, one resume); P24 history row 1:
  `1,5603.4068,0.0079580396,0.000989087,771.4,0.01201264,,0.56033948,`.
- **Code.** `git diff --quiet d16a744 HEAD -- src/strike_a_pose/train uv.lock pyproject.toml`
  exits 0 at `193c012`. Four existing tests assert it: `tests/test_fitted_prior.py:532`,
  `tests/test_pose_errors.py:315`, `tests/test_pose_errors_cross.py:180`,
  `tests/test_longrun030_files.py:260-265` (the last also diffs `src/` against `61946c8`). This
  slice must change training code, so these four guards are re-scoped (FR-005).
- **Memory.** 102,400 images × 49,152 bytes = 4,800 MiB held as one uint8 tensor; P24's other
  memory is about 2.6 GB (7,436.6 − 4,800). For 204,800 images the tensor alone is 9,600 MiB.
- **Time.** P24 load (decode of every train and val PNG) about 150 s per session; mean epoch
  722.11 s (656–788 s); final train fit and scoring about 340 s.
- **Precedent for bit-exact retraining here.** Slice 026 retrained arm R (run
  `ae-l128-direct-ref026-smpl_proc_v3-20261220T055754Z`) and reproduced the 10-epoch seed-0 run
  of 024 to the byte: `metrics.json` equal on every key they share, `history.csv` equal except
  `epoch_s`. The in-memory trainer on this machine (4 torch threads) is deterministic run to run.

## Feasibility findings from the code (why exactness is achievable)

1. **The images enter training in exactly one place.** `train_epoch`
   (`src/strike_a_pose/train/trainer.py:137-208`) uses only `images.shape[0]` (`:160`) and
   `images[idx]` with `idx = perm[i : i + batch_size]` (`:168-169`), then
   `to_float(shift_batch(...))`. The batch order comes from `torch.randperm(n, generator=gen)`
   (`:161`) on the dedicated generator `gen` (`:662`), independent of where the images live. An
   object with `.shape` and `__getitem__(LongTensor) -> uint8 tensor [m, 1, H, W]` returning the
   same bytes gives the same float batches, the same steps and the same weights.
2. **The bytes are fixed by `load_split`** (`trainer.py:99-129`): `round(image * 255)` to uint8
   in dataset order through one `DataLoader(..., shuffle=False, num_workers=0)` pass. Writing the
   same uint8 rows to a file in the same pass, instead of into a tensor, gives byte-identical rows.
3. **Global RNG consumption stays the same.** Each `DataLoader` iteration draws one value from the
   global torch RNG (its base seed) even with `num_workers=0`. Keeping the single `load_split`
   pass (same loader, same draw) for the disk path keeps the global RNG state identical after
   loading. In P24's recipe nothing in training reads the global RNG (`shift_px: 0`, `dropout:
   0.0`, `variational: false`; `objective.py:63-76` draws only when `k > 0`), but the disk path
   keeps the draw count anyway, so the property holds for every recipe.
4. **Other uses of the train images** after training (`trainer.py:762-781`): the train fit
   (`pose_head_scores`, `:899-918`, contiguous slices `images_u8[i : i + batch_size]`), the mean
   image (`image_mean(train["image"].reshape(n, -1))`, `:775`; `eval/baselines.py:112-125`
   reads contiguous row slices `rows[i : i + batch_size]`) and the PCA context column (`:777-780`,
   `to_float` of the whole matrix). The first two work on per-slice reads with identical values
   and identical batching; the PCA column needs every image in memory and is refused with the disk
   loader (P24 has `context_pca_k: null`).
5. **No worker processes, no prefetch thread.** Reads happen in the main process, in the order
   training asks for them. Nothing changes the arithmetic, the thread count or the RNG.
6. **Resume.** Every session already reloads the train split (`trainer.py:645`); the disk loader
   rewrites its pack file at the start of every session, so a resumed run reads the same bytes.
   RNG state, optimizer and scheduler come from `checkpoint.pt` as today (`:665-679`).
7. **Measurement.** `peak_rss_mb` is `ru_maxrss` (`runlog.py:73-78`). Rows read with `pread`
   land in the page cache, not in the process's resident set, so the run's peak RSS is the memory
   the process itself needs. A memory map would count touched file pages in `ru_maxrss` and blur
   that number; it is not used.

**Read strategy (designer choice).** A packed uint8 file per run, `train_images.u8` in the run
directory, row-major `[n, 1, 256, 192]` in dataset order, written by the `load_split` pass and read
per batch with one `os.preadv` per row (64 rows of 49,152 bytes per step). Per-file reads were
weighed and rejected: they would decode 64 PNGs per step in the main process (about 1–1.4 ms each
from P24's load time, so +100 to +140 s per epoch, +15–20 %), or need DataLoader workers that
compete with the 4 torch threads and add a second ordering mechanism. The pack costs what today's
load already costs (one decode pass per session, about 150 s on v4, about 300 s on v5); reading a
batch from it costs a few milliseconds from the page cache. The v4 pack (4,800 MiB) and a v5 pack
(9,600 MiB) fit the page cache beside a process of a few GB, so warm reads are expected; the probe
P1 bounds the cold case. Expected epoch time: as in memory, within run-to-run spread.

## Design decisions (designer, with reasons)

1. **Opt-in config key `train_images`**, values `memory` (default) and `disk`. Missing from a run
   directory's `config.yaml` it reads as `memory` (`LEGACY_VALUES`), so every existing config and
   run keeps its meaning and resumes. The default path keeps the in-memory tensor and every line
   of arithmetic; new run directories gain the line `train_images: memory` in `config.yaml`
   (records otherwise unchanged).
2. **Smallest code change.** One new module `src/strike_a_pose/train/disk_images.py` (the
   `DiskImages` reader/writer, about 70 lines); `trainer.py`: `load_split` gains
   `images_to: Path | None = None`, `_train_and_evaluate` passes the run directory's pack path when
   `train_images: disk` and deletes the pack once the train images are no longer needed;
   `config.py`: the key, its legacy value and two checks. `train_epoch`, `pose_head_scores`,
   `image_mean`, the eval code, the data package and the CLI do not change.
3. **Pack per session, in the run directory**, not a cache in `data/`: no cache keys, no stale
   cache to validate; the cost equals today's load. Deleted after the train fit and mean image are
   computed; a killed session leaves it, and the next session overwrites it.
4. **Two pre-gates (R1, L1) before the 3 h run.** R1 shows on real data that the default path at
   the new code still reproduces P24's first epoch (and that the environment still reproduces
   training at all); L1 shows the disk path does. Either failing stops the queue (saves about
   3 h). L1 costs nothing extra: the run continues from its epoch-1 checkpoint.
5. **Records-level gate, weights as support.** `metrics.json` is written with 6 significant digits
   (`runlog.dumps_exact`), so byte equality of the file is the strongest record-level test; the
   final weights compared tensor by tensor (while P24's checkpoint exists) close the remaining
   gap.
6. **Probe P1 on a synthetic 204,800-row file** (written, page cache dropped, read twice in random
   batches of 64 through `DiskImages`), because v5 does not exist yet and a v4-sized file fits the
   cache too easily to show the cold case. It costs about 5–10 min and 9,600 MiB of disk for a
   few minutes; the file is deleted after.
7. **Memory guard 9,728 MB** (as 030): R1 is P24's in-memory recipe (measured 7,436.6 MB + 2,048
   MB, rounded up). The disk run needs far less; one guard for every launch keeps the queue simple.
8. **No v5, no new arm, no seed.** Data stays `smpl_proc_v4`; no new poses are generated.

## Training-code guard (fixed now)

- **Files that may change under `src/`**: only `src/strike_a_pose/train/config.py`,
  `src/strike_a_pose/train/trainer.py` and the new `src/strike_a_pose/train/disk_images.py`.
  `uv.lock`, `pyproject.toml`, every other file under `src/` (the data, eval, models and datagen
  packages and `train/__init__.py`, `cli.py`, `guards.py`, `objective.py`) stay identical to
  `d16a744` / `193c012`.
- **Block B1 commit = `IMPL`** (code and tests only). The four existing guard tests are re-scoped
  in B1: `d16a744` against `uv.lock`, `pyproject.toml` and the train files that must not change;
  `61946c8` against `src/` minus `src/strike_a_pose/train` (FR-005). A new test pins the set of
  changed train files to the three above.
- **Before the gate passes**, the default path is shown unchanged by: (a) the test
  `test_default_path_matches_d16a744`, which runs `d16a744`'s trainer (extracted from git) and the
  new trainer on the committed fixture dataset with two configs (the fixture config with its PCA
  column; the same with a pose head and train fit) and requires byte-equal `metrics.json`,
  `history.csv` equal except `epoch_s`, and equal final weights; (b) R1 on real data; (c) the
  re-scoped guard tests.
- **The queue's guard** is `git diff --quiet $IMPL HEAD -- src/strike_a_pose/train uv.lock
  pyproject.toml` (block B2 commits the queue with `IMPL` filled in).
- **Rebase rule.** Only if R1 is DEFAULT_SAME and the gate is LOADER_EXACT does `IMPL` become the
  training-code base for later slices (032's queue uses `TRAIN_BASE=IMPL`; the handoff records it
  in block C). Records made at `d16a744` code (S30, P24, P48) and at `IMPL` are then comparable
  without a label. Otherwise the base stays `d16a744` plus the three named files, the disk loader
  is not used by 032, and the lead rules.

## Clarifications

### Session 2026-12-21 (operator and lead frame; designer details)

- Q1 Branch `031-disk-loader` from `030-long-run-v4` at `193c012`; never `main`; no pull request.
- Q2 Config `configs/smpl_proc_v4/ae_l128_direct_p24_disk.yaml` = `ae_l128_direct_p24.yaml` with
  `run_name: ae-l128-direct-p24disk-smpl_proc_v4` and one appended key `train_images: disk`.
  R1 has no config file: P24's config with `run_name` overridden in the queue.
- Q3 Override files (only the lead writes them): `data/default031.override` (R1 DIFFERS, go on),
  `data/loader031.override` (L1 DIFFERS, go on).
- Q4 Probe record `data/probe031.json`, copied to the results as `probe.json`; probe file
  `data/probe031.u8` (deleted by the probe).
- Q5 Budget: about 3.7 h; two tracked tasks of at most 2 h expected, three if epochs run slow,
  **at most four**. After a container rebuild, runbook steps 2–5 first in a task of their own
  (not counted); a regenerated `smpl_proc_v4` must match P24's `checksums.json` hash.
- Q6 Memory: MemAvailable ≥ 9,728 MB before every heavy launch; below it the queue stops with
  `QUEUE_INCOMPLETE` (memory held by another job), never `MEMORY_STOP`. Nothing else runs during
  the queue, tests included.

## Pre-registered rules (fixed 2026-12-21, before any result)

Values: `metrics.json` and `history.csv` as written, unrounded beyond what the trainer writes,
applied once. Noise unit **U = 2.09 mm** (as 025–030). Record P24: test **58.1753**, val
**59.9739**, train fit **48.9917**; mean `epoch_s` **722.1133 s** (15 rows).

- **R1 (default path, real data)**: R1's `history.csv` row 1 equals P24's row 1 on every column
  except `epoch_s` (string equality as written): **DEFAULT_SAME**; else **DEFAULT_DIFFERS** (the
  queue stops before L; only the lead writes `data/default031.override`; then every verdict
  carries "environment differs").
- **L1 (disk path, first epoch)**: L's row 1 equals P24's row 1 the same way: **E1_SAME**; else
  **E1_DIFFERS** (the queue stops; only the lead writes `data/loader031.override`).
- **E (equivalence; the primary rule)**, with Δ = L − P24 on test, val and train fit:
  - **LOADER_EXACT**: L's `metrics.json` byte-identical to P24's record, every `history.csv` row
    equal except `epoch_s` (15 rows), and W not WEIGHTS_DIFFER. (Then Δ = 0 on all three.)
  - **LOADER_WITHIN_U**: not exact, and |Δ| ≤ U on all three.
  - **LOADER_DIFFERS**: |Δ| > U on any of the three.
  - **INCOMPLETE**: L has no `metrics.json` (or `aborted.json`).
  Exactness is required for the clean pass; agreement at four decimals alone does not make
  LOADER_EXACT, and a mismatch anywhere in the records makes it LOADER_WITHIN_U at best.
- **W (weights, supporting E)**: with P24's and L's `checkpoint.pt` both in `runs/`, every tensor
  of `model` and `pose_head` equal (`torch.equal`): **WEIGHTS_EQUAL**, else **WEIGHTS_DIFFER**;
  either checkpoint missing: **not checked** (E then rests on the records).
- **S (speed)**, ρ = mean `epoch_s` of L (15 rows) / 722.1133 s: **SPEED_OK** if ρ ≤ 1.5;
  **SPEED_SLOW** if ρ > 1.5. ρ ≤ 1.10 is reported as "within run-to-run spread" (P24's epochs
  spanned 656–788 s, P48's 602–801 s).
- **M5 (memory projection for 204,800 train images)**: M5 = L's `peak_rss_mb` + 410 MB (label
  tensors that grow with the train set: joints, standardized targets, their float64 copies and
  the train-fit predictions, at most 4 KB per sample × 102,400 more samples). **MEM5_FITS** if
  M5 + 2,048 ≤ 15,555 MB; else **MEM5_TIGHT**. Reported beside it: whether M5 + 9,600 MB (the v5
  pack) ≤ 15,555 MB ("v5 pack fits the page cache").
- **D1 (descriptive: v5 time projection)**: per v5 epoch (3,200 steps) low = 2 × L's mean
  `epoch_s`, high = low + P1 `cold_read_s`; pack per session ≈ 2 × L's measured load time; wall
  for 15 and 30 v5 epochs (48,000 and 96,000 steps) and the task count at 2 h each. A
  projection, not a rule.
- **D2 (descriptive)**: L's load ("loaded train … (s)") per session, train wall, run wall,
  sessions, peak RSS against P24's 7,436.6 MB; P1's `write_s`, `cold_read_s`, `warm_read_s`,
  `cache_dropped`.

## What each outcome says (stated now)

- LOADER_EXACT: the disk loader is the same program as the in-memory trainer for this recipe: it
  changes where the bytes wait, not what the model sees. Every earlier record stays comparable
  with runs made with it.
- LOADER_WITHIN_U: something besides the storage changed (bytes, order, RNG or arithmetic); the
  numbers stay close, but a v5 result against P48 would carry an unknown offset.
- LOADER_DIFFERS: a defect; the loader must not be used.
- SPEED and M5 say whether 032 can run v5 in this container and what it costs.

## Expectation (designer, before any result; not a rule)

R1 DEFAULT_SAME; L1 E1_SAME; E LOADER_EXACT with W WEIGHTS_EQUAL. ρ ≈ 0.95–1.10 (SPEED_OK, within
spread). L's peak RSS ≈ 2,500–3,800 MB (the eval phase: val and test images, masks and their
float copies), M5 ≈ 2,900–4,200 MB (MEM5_FITS; the v5 pack fits the page cache). Load per session
≈ 150–200 s. P1: write ≈ 1–4 min, cold read ≈ 1–10 min for 204,800 rows (unknown virtual disk),
warm read ≈ 5–30 s. Projected v5 epoch ≈ 1,400–1,600 s warm; 15 v5 epochs ≈ 6–7 h (four or five
tasks). Nothing depends on this.

## Limits (stated in the results README)

- One recipe (arm D, P24's config) and one seed; exactness is shown for it, on this machine type
  with 4 torch threads. A recipe that draws from the global RNG in training (shifts, dropout, the
  VAE) is covered by the fixture tests only.
- The default path is shown unchanged on the fixture against `d16a744` and on real data for one
  epoch (R1), not for a full in-memory run at the new code.
- P1 is a synthetic read pattern on a file of v5's size, not a v5 training run; the page cache
  behaviour of a real 032 run (with its own process memory) lies between P1's cold and warm
  passes.
- M5 is a projection from v4 plus a computed label-memory bound; 032 measures the real peak.
- The PCA context column is not available with the disk loader (refused at config time).
- `strike-a-pose-eval pose-errors` still loads a whole split into memory (it calls
  `load_split` without `images_to`); on a 204,800-image train split it would need about 11–12 GB.
  This slice does not change it (see doubt 6).
- Synthetic data only; P24's test set (800 poses × 8 views).

## Designer doubts (for the lead to rule on)

1. **R1 costs about 15 min** (one in-memory epoch on real data, peak about 7.4 GB). It is the only
   real-data check of the default path at the new code and separates "environment drift" from
   "loader defect" if L1 fails. Alternative: drop R1 and rely on the fixture test against
   `d16a744`. Keep?
2. **E requires byte-identical `metrics.json` plus equal history**, not only the three headline
   numbers at four decimals. Stricter than asked; a difference in a sixth significant digit of an
   image metric would turn EXACT into WITHIN_U. Accept?
3. **Probe P1 drops the page cache** (`echo 3 > /proc/sys/vm/drop_caches`, writable here) and
   writes a 9,600 MiB file for a few minutes. The drop is VM-wide (nothing else runs) and costs
   only re-reads. Alternative: skip P1 and let 032 measure the cold case. Keep?
4. **Two commits in block B** (B1 code and tests = `IMPL`; B2 config, queue and file test naming
   `IMPL`), because a commit cannot name itself. Accept?
5. **Re-scoping four existing guard tests** (pathspec only) is the one change to existing tests.
   Alternative: delete them and rely on the new test. Re-scope is proposed.
6. **`pose-errors` on v5's train split will not fit** (about 11–12 GB). 032 can skip the
   train-split analysis (the trainer's own train fit, which this slice makes disk-backed, gives
   the gap), or a later slice passes `images_to` there too. Not in 031's scope by the brief.
7. **Pack per session** repeats the decode at every resume (about 150 s on v4, 300 s on v5, as
   today's load). A cached pack in `data/` would save it but needs keys and validation. Accept the
   per-session pack?
8. **Cap four tasks, two expected.** A slow loader (ρ near 1.5) makes it three; the fourth covers
   a regenerated v4 or a slow disk.
9. **Next-step rows are proposals.** The lead puts the fired row to the operator.

## Lead review

Pending (before any file or result).

## Functional requirements

- FR-001 Config key `train_images` (`memory` default, `disk`), legacy value `memory`, checks:
  one of the two values; `disk` needs `context_pca_k: null` (plan.md "Code").
- FR-002 `src/strike_a_pose/train/disk_images.py` (`DiskImages`, `PACKED`), and the `trainer.py`
  changes of plan.md "Code"; nothing else under `src/`.
- FR-003 Default path bit-identical: fixture test against `d16a744`'s trainer; R1 on real data.
- FR-004 Tests `tests/test_disk_images.py` (B1) and `tests/test_loader031_files.py` (B2), per
  tasks.md.
- FR-005 Re-scoped guard expressions in `tests/test_fitted_prior.py`, `tests/test_pose_errors.py`,
  `tests/test_pose_errors_cross.py`, `tests/test_longrun030_files.py`; no other change to existing
  tests unless a test enumerates `TrainConfig` keys (then only that enumeration, reported at hand
  back).
- FR-006 Config `configs/smpl_proc_v4/ae_l128_direct_p24_disk.yaml` and queue
  `docs/campaign-scripts/loader031_queue.sh` (plan.md, full text). No change to `uv.lock`,
  `pyproject.toml`, `splits/`, existing configs or campaign scripts; no new dependency.
- FR-007 Results `docs/results/031-disk-loader/` (records only, no `.pt`, no pack or probe file):
  README applying R1, L1, E, W, S, M5, D1, D2 and the decision table, with limits, expectation vs
  outcome and an **ELI5** section; roadmap bullet; handoff note; the guard rebase recorded if it
  applies.

## Decision table (fixed now; the README copies the row that fires; every row is a proposal to the operator)

| Gate state | S | M5 | Proposed next |
|---|---|---|---|
| R1 DEFAULT_DIFFERS (queue stopped) | – | – | **Environment first**: the in-memory trainer no longer reproduces P24's first epoch on this machine, so no exactness test can pass. A diagnostic slice (library versions, thread count, CPU flags against P24's `run_info.json` `env`) before any loader or v5 work. |
| L1 E1_DIFFERS (queue stopped), R1 SAME | – | – | **Fix the loader**: compare the pack bytes with the in-memory tensor and the first batches on real data (minutes, no training), fix, repeat 031. |
| LOADER_EXACT | SPEED_OK | MEM5_FITS | **032: v5 superset with the disk loader.** Rebase the training-code guard to `IMPL`; generate v5 (25,600 train poses, v4 ⊂ v5, same val and test) and train arm D at the long horizon with `train_images: disk`, against P48, using the D1 wall-time projection for the budget. |
| LOADER_EXACT | SPEED_SLOW | MEM5_FITS | **Choose**: 032 as above at the projected (longer) wall time, or a small read-speed slice first (coalesced reads of sorted rows, or a read-ahead of the next batch), gated by the same exactness rule. |
| LOADER_EXACT | any | MEM5_TIGHT | **Memory first**: find the peak (eval phase or labels) and cut it (score splits in batches) before 032. |
| LOADER_WITHIN_U | any | any | **Find the cause before 032**: a short diagnosis (pack bytes against the in-memory tensor; first batches; RNG draw counts), then a repeat of the gate. Alternative for the operator: 032 with the label "loader within U" and a disk-loader rerun of its baseline (P48, about 6 h) so that both arms share the loader. |
| LOADER_DIFFERS | any | any | **Defect**: do not use the disk loader; fix and repeat 031. |
| INCOMPLETE | – | – | Relaunch the queue (it resumes); decide nothing on partial records. |

With a lead override (`default031.override` or `loader031.override`) the rows apply to the
labelled values, and the guard is not rebased.

## ELI5

The model learns from about a hundred thousand small pictures. Today the program puts all of
them in the computer's memory before it starts, and that only just fits. The next step wants
twice as many pictures, which would not fit. So this slice teaches the program to keep the
pictures in one big file on disk and to fetch just the 64 it needs for each learning step. To
be sure nothing else changed, we repeat an old training run exactly as before, only with the
new fetching, and ask for the very same answer, down to the last digit, that the old run gave
(about 58.18 mm on the test pictures). We also time it, check how much memory it now needs, and
time how fast the disk can hand over pictures for a set twice as big. If the answer is the same,
fast enough and small enough, the next slice can try the bigger set of poses; if not, we fix the
fetching first. The operator makes that choice.

## Lead rulings (2026-12-21, before any result)

1. R1 stays: it is the only real-data check of the default path.
2. Gate E as written (byte-equal `metrics.json` and equal history) is accepted; it is stricter than
   three numbers at four decimals.
3. Probe P1 stays. If the page cache cannot be dropped in this container, the cold case is reported
   as "not measured" and left to 032; this never fails the queue.
4. Block B is two commits (B1 is `IMPL`, B2 names it).
5. The four existing guard tests are re-scoped (pathspec only), not deleted.
6. For 032: `pose-errors` still loads a whole split, so the v5 train-split analysis is either
   skipped or needs its own change. Recorded here, decided in 032.
7. The pack is rewritten each session; no cached pack in `data/`.
8. A killed session may leave its pack in the run dir until the next session overwrites it.
9. Exactness is shown on one recipe and one seed; recipes that draw from the global RNG are covered
   by fixture tests only. The README states this limit.
