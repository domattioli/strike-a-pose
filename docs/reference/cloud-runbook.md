# Cloud runbook — getting a working machine and keeping experiments alive

Written 2026-12-10 from what actually worked (and failed) in slices 022–023. Machine seen:
4 cores, 15 GB RAM, CPU only (Xeon with AVX-512 / AMX). Paths assume `/home/user/strike-a-pose`.

## 1. First five minutes in a new session: what state is the container in?

    cd /home/user/strike-a-pose && git status -sb && git log --oneline | head -3
    uptime                                     # "up 0 min" = just rebooted
    ls runs data data/generated 2>&1 | head -30
    ls -la assets/smpl/ /home/user/smpl-assets/ 2>&1
    grep ANCHOR_OK data/headz022_anchor.ok 2>&1
    flock -n data/smpl_queue.lock true && echo "no queue running"

Three possible states:

| State | Signs | What to do |
|---|---|---|
| Warm | `data/generated/smpl_proc_v3` (1.4 GB), `assets/smpl/SMPL_NEUTRAL.npz`, anchor file, `.venv` | go to step 6 |
| Rebooted | as warm, `uptime` near 0, processes gone | nothing lost but running jobs; re-run idempotent queue |
| Fresh container | repo freshly cloned, no `data/`, no `assets/smpl/` | steps 2–5 (≈ 50 min) |

## 2. Branch

    git fetch origin 023-beta-up && git checkout 023-beta-up     # or the newest slice branch

Never work on `main`. New slice = new branch from the newest slice branch (stacked).

## 3. SMPL model (licensed; NEVER commit)

The file lives in the operator's private repo `domattioli/smpl-assets`. It is not in the
session's default repository scope: add it with the `add_repo` tool (owner `domattioli`, repo
`smpl-assets`, read access), clone it to `/home/user/smpl-assets`, then

    mkdir -p assets/smpl && cp /home/user/smpl-assets/SMPL_NEUTRAL.npz assets/smpl/
    git status --short | grep -c assets    # must print 0 (assets/ is git-ignored)

The copy used on 2026-12-02 was 86,815,908 bytes. If the repo cannot be attached, stop and ask
the operator; there is no other source (see `docs/data-assets.md`).

## 4. Environment and dataset

    uv run --locked pytest -q                  # builds .venv (5.5 GB) on first use; 659 passed
    uv run --locked strike-a-pose-data generate --config configs/smpl_proc_v3/generate.yaml --seed 0 \
      && uv run --locked strike-a-pose-data validate data/generated/smpl_proc_v3      # ≈ 30 min, prints OK

Never `uv sync`, never add a dependency. Run the generation as a tracked background command
(step 6). Then check the content hash equals the pin
`d3cc3594061d300552d9050f250bbd1c3bdbe5fc113033160d42d0c4a27b88f7`:

    uv run --locked python -c "import json;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;print(h(m('data/generated/smpl_proc_v3'))==json.load(open('splits/smpl_proc_v3.json'))['manifest_content_sha256'])"

The split file `splits/smpl_proc_v3.json` is committed; do not regenerate it. Train split =
51,200 images. A `SplitCommitWarning` is expected.

## 5. Environment anchor (before any campaign in a fresh container)

    uv run --locked strike-a-pose-eval baseline --config configs/smpl_proc_v3/baselines.yaml   # ≈ 16 min

Compare `runs/baselines-smpl_proc_v3-*/metrics.json` with
`docs/results/smpl-campaign-015/baselines-smpl_proc_v3-20261023T004719Z/metrics.json`: all 98
recorded leaves must match exactly. Known and accepted differences: `dataset/manifest_sha256`
(raw hash changes with regeneration; the content hash does not) and the `boundary_f1` keys
(added by slice 020). If it passes, write the marker the queues check:

    echo "ANCHOR_OK $(date -u +%FT%TZ) <baseline run dir> splits_equal=True(...) checksums_equal=True" > data/headz022_anchor.ok

One owner only: do not let an agent and the lead both start the baseline.

## 6. Running anything longer than a few minutes

**The container is suspended / rebooted when the session goes idle.** What failed on 2026-12-02:
a detached job (`setsid nohup`) plus an hourly scheduled check-in — the machine rebooted between
check-ins every time and a 60-epoch run made zero progress for three hours.

**What works:** run the job as ONE tracked background command of the Bash tool
(`run_in_background: true`, `timeout: 7200000` — 2 h is the hard cap). The session is notified
when it exits, and the machine stayed up for the whole task both times (2026-12-02 and 12-09).

    cd /home/user/strike-a-pose && sh data/<queue>.sh >> data/<queue>.log 2>&1

Rules of thumb:

- Budget ≤ 113 min per task. Measured: ≈ 5.3 min/epoch for the 128-d VAE (10 epochs incl. eval
  ≈ 54–57 min), prior sampling ≈ 2–3 min, dataset load ≈ 80–120 s per (re)start.
- Queues are idempotent (skip finished steps, resume unfinished training from `checkpoint.pt`
  per epoch), so "run the same command again" is always the recovery.
- Put the most important arm first; sample right after each training so a partial task still
  yields a complete record.
- Model new queues on `docs/campaign-scripts/beta023_queue.sh` (lock `data/smpl_queue.lock`,
  preflight: data complete, content hash, anchor marker, configs load, `src/` clean; OOM guard
  12 GB; terminal lines `QUEUE_DONE` / `QUEUE_INCOMPLETE` / `MEMORY_STOP`). Copy the script to
  `data/` and run the copy.
- Do not poll with `sleep`; one short Monitor on the log to confirm the preflight passed is
  enough, then wait for the completion notification.
- Scheduled tasks (`create_trigger` / `send_later`) wake the session but do not keep the
  machine alive between firings. Delete any you create when done (none exist as of 2026-12-10).

**60-epoch runs (≈ 5.5–6.4 h)** are untested in this setup. The proposed way is chaining: start
the next 2 h tracked task the moment the previous one's notification arrives (the queue resumes
from the last finished epoch; each restart costs one partial epoch + the data reload). This only
works while the operator's session stays open and active for the whole time. The alternative is
the operator's own machine: clone, steps 3–5, `sh docs/campaign-scripts/<queue>.sh`.

Not feasible: GitHub Actions (the dataset cannot be built without the SMPL file; the repo is
public). Possible but a design change: bf16 autocast (measured 0.197 vs 0.348 s/step, 1.75×) —
changes numerics, so every control would need a rerun in bf16.

## 7. After a campaign

Copy records (never checkpoints) to `docs/results/<slice>/`: per train run `config.yaml
history.csv metrics.json recon_val.png run_info.json`; per sample run `config.yaml run_info.json
samples.json samples.png`. Compare with `strike_a_pose.eval.generative.compare_prior` /
`load_gen_entry` (snippet in `specs/023-beta-up/plan.md` "Results"), or `scripts/generative.py
report` for full 021-style verdicts (flags `--names`, `--extra`, `--versus`, `--tried`,
`--split both`, `--json`; command in `specs/022-head-on-z/plan.md` "Campaign"). Write the README
(verdict line, table, rails, limits, ELI5), add the roadmap bullet, tick tasks, commit with the
session's trailers, push. `git status` must not list `assets/`, `runs/` or `data/`.
