# 031 disk loader: does reading the train images from disk reproduce P24 exactly, and what does it cost?

Verdicts (rules R1, L1, E, W, S, M5, D1, D2, fixed 2026-12-21 before any result):

- **R1 DEFAULT_SAME.** The in-memory path at the new code (`train_images: memory`, run name
  `ae-l128-direct-p24mem1-smpl_proc_v4`, epoch 1 only) writes the same `history.csv` row 1 as
  P24 on every column except `epoch_s`. The environment still reproduces P24's first epoch.
- **L1 E1_SAME.** The disk path's row 1 equals P24's row 1 the same way.
- **E LOADER_EXACT.** L's `metrics.json` is byte-identical to P24's record, all 15 `history.csv`
  rows equal except `epoch_s`, and W is not WEIGHTS_DIFFER. L: test 58.1753, val 59.9739, train
  fit 48.9917 mm; delta = 0.0, 0.0, 0.0.
- **W WEIGHTS_EQUAL.** P24's and L's `checkpoint.pt` (both still in `runs/`): every tensor of
  `model` and `pose_head` equal (`torch.equal`).
- **S SPEED_OK.** Mean `epoch_s` of L 591.97 s against P24's 722.1133 s: rho = 0.820 (at most
  1.10: "within run-to-run spread" by the rule's wording). L's epochs ran 554.7 to 670.6 s.
- **M5 MEM5_FITS.** L's peak RSS 6,216.9 MB (P24 7,436.6 MB); M5 = 6,216.9 + 410 = 6,626.9 MB;
  M5 + 2,048 = 8,674.9 MB at most 15,555 MB. Reported beside it: "v5 pack fits the page cache"
  is **False** (6,626.9 + 9,600 = 16,226.9 MB, 672 MB above 15,555 MB). See "Memory" below: the
  peak is not where the expectation put it.

Decision row: **LOADER_EXACT + SPEED_OK + MEM5_FITS: 032 v5 superset with the disk loader;
rebase the guard to `IMPL`.** The lead puts it to the operator; nothing is decided here.

Spec: `specs/031-disk-loader/spec.md`. Plan and tasks in the same folder. Records in this folder:
the disk run L (`ae-l128-direct-p24disk-smpl_proc_v4-20261221T112902Z`), the in-memory
first-epoch run R1 (`ae-l128-direct-p24mem1-smpl_proc_v4-20261221T111603Z`, `config.yaml`,
`history.csv`, `run_info.json` only) and the probe record `probe.json`. No `.pt` files, no pack
file, no probe file.

## What ran

- **L**: `configs/smpl_proc_v4/ae_l128_direct_p24_disk.yaml`. P24's config with `run_name` and
  one added line `train_images: disk` only. Arm D recipe (plain AE, 128-d latent, pose weight
  10,000, final weights, seed 0, head 256 x 256) on `smpl_proc_v4`: 12,800 train poses (102,400
  images), 15 epochs of 1,600 steps = 24,000 steps. The 102,400 train images go once per session
  into `train_images.u8` in the run directory and are read per batch with `os.preadv`; the file
  was deleted after the train fit and mean image (no `train_images.u8` is left in the run
  directory).
- **R1**: the same recipe at the new code with the default `train_images: memory`, stopped after
  epoch 1 (rule R1).
- **Probe P1**: a synthetic 204,800-row file (the size of v5's train images), written, page cache
  dropped, read twice in random batches of 64 through `DiskImages`, then deleted.
- No change under `src/` after block B1 (`5020624`, `IMPL`); `git diff --quiet 5020624 HEAD --
  src/strike_a_pose/train uv.lock pyproject.toml` exits 0 at the time of writing. Against
  `d16a744` only `config.py`, `trainer.py` and the new `disk_images.py` differ (pinned by a
  test).

## Equivalence: P24 record against L

| Quantity | P24 (029 record) | L (this slice) |
|---|---|---|
| Test head (mm) | 58.1753 | 58.1753 |
| Val head (mm) | 59.9739 | 59.9739 |
| Train fit (mm, 102,400 images) | 48.9917 | 48.9917 |
| Final `train_pose` | 0.058238132 | 0.058238132 |
| `metrics.json` byte-equal | n/a | yes |
| `history.csv` equal but `epoch_s` (15 rows) | n/a | yes |
| Weights (`model`, `pose_head`) | n/a | WEIGHTS_EQUAL |

R1's row 1 and L's row 1 equal P24's row 1 (`train_loss` 5603.4068, `val_loss` 0.0079580396,
`train_pose` 0.56033948) on every column except `epoch_s`.

## Speed and memory

| Run | Mean epoch_s | Min | Max | Load per session | Peak RSS |
|---|---|---|---|---|---|
| P24 (029, in memory) | 722.11 | 655.8 | 788.4 | about 150 s (plan figure) | 7,436.6 MB |
| P48 (030, in memory) | 697.75 | 602.2 | 800.6 | about 147 s on resume (plan figure) | 7,593.2 MB |
| R1 (this slice, in memory, 1 epoch) | 559.7 (epoch 1) | n/a | n/a | 216 s | not recorded here |
| **L (this slice, disk)** | **591.97** | **554.7** | **670.6** | **121 s, 124 s, 128 s** | **6,216.9 MB** |

L ran as three sessions (start epochs 1, 2 and 11; the same git commit `f85bc36`, dirty false,
in each). Train wall 8,880.7 s, run wall 9,426.5 s (2.62 h). L's epochs are faster than P24's,
not slower. The disk read is not the cost of an epoch here; a quicker machine period or an
unrelated difference in the container cannot be ruled out (R1's in-memory epoch 1 took 559.7 s,
L's 554.7 s, in the same hour), so the speed-up is not credited to the loader.

## Memory: why the peak is 6.2 GB (hypothesis; partly measured)

The designer expected 2.5 to 3.8 GB (the eval phase). L peaked at 6,216.9 MB. `run_info.json`
holds one peak for the whole run and no per-session or per-phase peaks, so the phase cannot be
read from the record. A read-only check after the queue (not part of the record, nothing
trained): loading the val split and the test split as `_train_and_evaluate` does, then `to_float`
on each, gave a process peak of 907.7 MB after setup, 1,507 MB with the val split loaded, 3,908
MB after val's float32 matrix (1.26 GB; `u8.to(float32) / 255` makes a second temporary of the
same size), and 5,708 MB after test's float32 matrix while val's was still alive.

Likely cause (hypothesis, not proven for L's run itself): the peak is in the scoring phase after
the train images are released, where val's and test's float32 image matrices (1.26 GB each, plus
a temporary of the same size during the conversion) are held at the same time, plus the masks
(0.3 GB each), the model and the interpreter. That reaches about 5.7 GB in the check; scoring
batches, the figure and allocator slack account for the remaining 0.5 GB. If so, the 102,400
train images contribute nothing to L's peak (the pack file sits in the page cache, as the design
intends), and P24's 7,436.6 MB was the in-memory train tensor (5.03 GB) in the training phase
plus about the same eval-phase floor.

What it implies:

- The M5 rule is applied as written (peak + 410 MB): 6,626.9 MB, MEM5_FITS. The 410 MB covers
  only the labels that grow with the train set.
- This cause does **not** scale with the train size: the val and test splits are the same size in
  v5 (6,400 images each). Only the label tensors (joints, standardized targets, train-fit
  predictions: about 4 KB per sample) grow, as the rule already assumes. So the v5 peak should
  stay near 6.6 GB and its training-phase RSS lower, not higher.
- The 9,600 MB pack and the 6.6 GB eval-phase peak do not coexist in time: the trainer unlinks
  the pack before the eval phase. The "v5 pack fits the page cache" flag (False, by 672 MB) is
  computed as the rule says (peak + 9,600 MB), which adds the two peaks of different phases; it
  is not evidence that the pack will be evicted during training. P1's cold pass (below) shows the
  read cost is small even with a cold cache.
- 032 can cut the floor by scoring in batches (convert to float per batch, not per split); it
  is not needed for MEM5_FITS and was not done here (ruling: no change to `src/`).

## P1: probe (descriptive)

`probe.json`: rows 204,800, row bytes 49,152, batch size 64; write 3.6 s; page cache dropped
(`cache_dropped` true); cold read 14.5 s; warm read 2.4 s. A full pass over a v5-sized file in
random batches of 64 costs 14.5 s cold and 2.4 s warm. (3.6 s to write 9,600 MiB means the write
itself stayed in the page cache; the cold pass is the measure that counts.) The expectation said
1 to 10 minutes cold; the disk is much faster than that.

## D1: v5 time projection (descriptive; a projection, not a rule)

Per v5 epoch (3,200 steps, 204,800 train images): low = 2 x 591.97 = 1,184 s; high = low + 14.5 =
1,198 s. Pack per session about 2 x 124.3 = 249 s (the mean of L's three loads).

| v5 horizon | Steps | Epoch hours | Per-epoch time | Pack per session | Tasks of 110 min (epoch time only) |
|---|---|---|---|---|---|
| 15 epochs | 48,000 | 4.93 to 4.99 h | 1,184 to 1,198 s | about 249 s | 2.7 |
| 30 epochs | 96,000 | 9.87 to 9.99 h | 1,184 to 1,198 s | about 249 s | 5.4 |

Add the pack per session (about 4 min each), the train fit and scoring (about 6 min on v4,
longer on 204,800 images), and the loss of a partial epoch at each task cap: a 15-epoch v5 run is
about 5.3 to 5.5 h (three to four tasks); a 30-epoch run about 10.5 to 10.8 h (six to seven
tasks). The 032 plan sets the budget. The speed ratio rests on L's epochs being faster than P24's
(rho 0.82); at P24's 722 s the 15-epoch figure would be about 6.0 h of epochs.

## D2: L's sessions (descriptive)

Sessions start at epochs 1, 2 and 11; loads (log) 121, 124 and 128 s (R1: 216 s). Train wall
8,880.7 s; run wall 9,426.5 s. Peak RSS 6,216.9 MB against P24's 7,436.6 MB (-1,219.7 MB).

## Decision-table row that fires

Copied from the spec (`specs/031-disk-loader/spec.md`):

| Gate state | S | M5 | Proposed next |
|---|---|---|---|
| LOADER_EXACT | SPEED_OK | MEM5_FITS | **032: v5 superset with the disk loader.** Rebase the training-code guard to `IMPL`; generate v5 (25,600 train poses, v4 ⊂ v5, same val and test) and train arm D at the long horizon with `train_images: disk`, against P48, using the D1 wall-time projection for the budget. |

Here: R1 DEFAULT_SAME, L1 E1_SAME, E LOADER_EXACT (W WEIGHTS_EQUAL), S SPEED_OK, M5 MEM5_FITS. No
lead override and no "environment differs" label applies. The row is a proposal; the lead puts it
to the operator.

## What the outcome implies (copied from the spec)

LOADER_EXACT: the disk loader is the same program as the in-memory trainer for this recipe: it
changes where the bytes wait, not what the model sees. Every earlier record stays comparable with
runs made with it. SPEED and M5 say whether 032 can run v5 in this container and what it costs.

Guard base: R1 is DEFAULT_SAME and E is LOADER_EXACT, so by the spec's rebase rule `IMPL` (`5020624`,
block B1) becomes the training-code base for later slices (032's queue uses `TRAIN_BASE=IMPL`).
Records made at `d16a744` code (S30, P24, P48) and at `IMPL` are comparable without a label. No
file changed in this block; the handoff records the new base.

## Expectation vs outcome

Expected before the run (designer, not a rule): R1 DEFAULT_SAME; L1 E1_SAME; E LOADER_EXACT with
W WEIGHTS_EQUAL; rho 0.95 to 1.10; peak RSS 2,500 to 3,800 MB; load 150 to 200 s per session;
P1 write 1 to 4 min, cold read 1 to 10 min, warm read 5 to 30 s; v5 epoch 1,400 to 1,600 s;
15 v5 epochs 6 to 7 h.

- R1, L1, E, W: as expected.
- rho 0.82: below the band (faster than expected); see "Speed and memory".
- Peak RSS 6,217 MB: above the band; the peak is in the scoring phase, not in training (see
  "Memory").
- Load 121 to 128 s: below the band.
- P1: write 3.6 s, cold read 14.5 s, warm read 2.4 s: far below every band.
- v5 epoch 1,184 to 1,198 s: below the band; 15 v5 epochs about 4.9 h of epochs.

## Checks

- L `metrics.json`: `selection.weights` final at epoch 15; `training.steps` 24,000;
  `train_fit.samples` 102,400.
- L `config.yaml` has `train_images: disk`; R1's has `train_images: memory`.
- L `history.csv` 15 rows; R1's 1 row.
- `run_info.json` (L): three sessions, every one with git commit `f85bc36` (the B2 commit) and
  dirty false. Dataset `checksums_sha256` 1ef459d2...ca49 (the value in `Q_REC`); split file
  SHA-256 f5a7ab6d...3253.
- No `train_images.u8` in L's run directory; `data/probe031.u8` absent.
- No `STALE`, `QUEUE_INCOMPLETE` or `MEMORY_STOP` line in `data/loader031_queue.log`; it ends
  `QUEUE_DONE`.
- Tests at head (run once, nothing else running): 820 passed.

## Run log

| Run | Mean epoch_s | Train wall | Run wall | Peak RSS |
|---|---|---|---|---|
| R1 (epoch 1, in memory) | 559.7 | n/a | n/a | not read |
| L (15 epochs, disk) | 591.97 s (554.7 to 670.6 s) | 8,880.7 s | 9,426.5 s (2.62 h) | 6,216.9 MB |
| Probe P1 | n/a | n/a | about 26 s (log 14:09:30 to 14:09:56) | n/a |

- Two tracked tasks. Task 1 (11:16 UTC) ran R1, L1 and L's epochs 2 to 10; task 2 (13:16 UTC)
  resumed at epoch 11, scored, ran the probe and reached `QUEUE_DONE` at 14:09:56 UTC. Two
  `resume` lines, no `STALE`, no `QUEUE_INCOMPLETE`, no `MEMORY_STOP`. Nothing else ran during the
  queue.
- The queue's `peak_rss_mb` line: 6216.9 (need 9728).

## Limits (spec)

- One recipe (arm D, P24's config) and one seed; exactness is shown for it, on this machine type
  with 4 torch threads (lead ruling 9). A recipe that draws from the global RNG in training
  (shifts, dropout, the VAE) is covered by the fixture tests only.
  Correction (2026-12-21, spec 033): the sentence above is wrong: no fixture test ran the disk
  loader with shifts, dropout or the VAE. Spec 033 adds the VAE case (`tests/test_kept033_files.py`);
  shifts and dropout with the disk loader remain untested.
- The default path is shown unchanged on the fixture against `d16a744` and on real data for one
  epoch (R1), not for a full in-memory run at the new code.
- P1 is a synthetic read pattern on a file of v5's size, not a v5 training run; the page cache
  behaviour of a real 032 run (with its own process memory) lies between P1's cold and warm
  passes.
- M5 is a projection from v4 plus a computed label-memory bound; 032 measures the real peak. The
  cause of L's 6.2 GB peak is a hypothesis supported by a read-only measurement, not proven for
  L's run.
- The PCA context column is not available with the disk loader (refused at config time).
- `strike-a-pose-eval pose-errors` still loads a whole split into memory (it calls `load_split`
  without `images_to`); on a 204,800-image train split it would need about 11 to 12 GB. This slice
  does not change it. For 032 (lead ruling 6): the train-split `pose-errors` analysis on v5 is
  either skipped (the trainer's own train fit gives the gap) or needs its own change; decided in
  032.
- Synthetic data only; P24's test set (800 poses x 8 views).

## ELI5

The model learns from about a hundred thousand small pictures. Until now the program kept all of
them in the computer's memory before it started, and that only just fit. The next step wants
twice as many pictures, which would not fit. So we taught the program to keep the pictures in one
big file on disk and to fetch just the 64 it needs for each learning step. To be sure nothing
else changed, we repeated an old training run exactly as before, only with the new fetching, and
asked for the very same answer, down to the last digit. We got it: 58.1753 mm on the test
pictures, the same numbers in every record, and even the learned weights identical. The new way
was not slower (a bit faster, in fact), it used less memory (6.2 GB instead of 7.4 GB), and the
disk handed over a whole bigger set of pictures in about 15 seconds. The memory that is left is
spent when the program checks its answers, not when it learns, so it does not grow with a bigger
training set. We tried one recipe and one starting seed, so this shows the new fetching is safe
for this run, not for every possible one. The next step on the table is to build the bigger set
of poses and train on it; the choice is left to the operator.
