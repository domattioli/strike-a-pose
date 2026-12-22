# Implementation Plan: Does beta 0.2 buy back prior validity on v5, and at what price?

Spec: [spec.md](spec.md). Branch `034-beta-up-v5` (base `3d52b79`). Seven configs, one queue, one test file,
then the campaign and results. No change under `src/`.

## Files

| File | New | Content |
|---|---|---|
| `configs/smpl_proc_v5/ae_l128_vae_beta0.2_pose_l0.03_k48b2.yaml` | yes | arm K48b2 |
| `configs/smpl_proc_v3/sample_repro034.yaml` | yes | rule H0 |
| `configs/smpl_proc_v3/sample_k48v5_fresh034.yaml` | yes | K0: K48v5's fresh samples |
| `configs/smpl_proc_v3/sample_k48b2_fresh034.yaml` | yes | K48b2's fresh samples |
| `configs/smpl_proc_v3/sample_k48b2.yaml` | yes | K48b2's seed-0 samples |
| `configs/smpl_proc_v3/probe_k48b2.yaml` | yes | latent probe for the round trip |
| `configs/smpl_proc_v3/roundtrip_k48b2.yaml` | yes | round trip |
| `docs/campaign-scripts/beta034_queue.sh` | yes | queue (full text below) |
| `tests/test_beta034_files.py` | yes | config, queue, record and no-code-change tests |
| `docs/results/034-beta-up-v5/` | yes, block C | records and README after the run |

Nothing else changes in block B. If block B finds that a change under `src/` is needed, stop and hand
back to the lead.

## Configs (full text)

`configs/smpl_proc_v5/ae_l128_vae_beta0.2_pose_l0.03_k48b2.yaml` (K48v5's file with the header, `run_name` and `beta` lines replaced; every other line byte-identical):

    # spec 034 arm K48b2: 033 K48v5 (ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml) with beta 0.2 in place of 0.1; nothing
    # else differs: smpl_proc_v5 (25,600 train poses), 15 epochs = 48,000 optimizer steps, disk loader, seed 0.
    run_name: ae-l128-vae-beta0.2-pose-l0.03-k48b2-smpl_proc_v5
    run_root: runs                         # git-ignored
    seed: 0
    dataset_dir: data/generated/smpl_proc_v5
    split_file: splits/smpl_proc_v5.json
    latent_dim: 128                        # spec 019: 2x the predecessor size
    channels: [16, 32, 64, 128, 256, 256]  # 6 stride-2 blocks: 256x192 -> 4x3 (research R2)
    epochs: 15                             # spec 033: equal steps with V1 (15 x 3200 = 48000 = 60 x 800; cosine horizon 48000)
    batch_size: 64
    lr: 0.001
    lr_schedule: cosine                    # per-step decay to 0
    eval_splits: [val, test]
    select_weights: best_val               # scored: best_val (best.pt) | final (last epoch)
    context_pca_k: null                    # no PCA column: memory (spec 010 FR-014)
    iou_threshold: 0.075                   # 003 default
    figure_split: val
    figure_samples: 6                      # same samples as the 003 figure
    # Training variants (spec 011): all at their defaults, the plain AE (as configs/ae.yaml).
    mask_weight: 0.0                       # alpha of the mask-weighted MSE (0: plain MSE)
    variational: true                      # spec 021: VAE (logvar head + KL term)
    beta: 0.2                              # spec 034: the one lever (K48v5: 0.1; 023 arm B: 0.2 at 10 epochs)
    weight_decay: 0.0                      # AdamW decoupled weight decay (every parameter)
    shift_px: 0                            # per-sample integer shifts of the train images
    dropout: 0.0                           # dropout on the latent (training only)
    pose_weight: 0.03                      # spec 021: lambda as L2; the head reads mu (deterministic)
    # Run guards (spec 012; campaign procedure: docs/HANDOFF.md): stop after 10 epochs without a
    # new val minimum, from epoch 20 on (the cosine schedule stays planned for all epochs; the
    # scored weights stay the best-val epoch's), and abort a diverging run (exit 5, aborted.json).
    early_stop: null                       # spec 033: min_epochs 20 > 15 epochs, the guard could never fire (it did not fire in V1)
    abort_on_divergence: true              # non-finite losses, or train loss > ratio x epoch 1's
    divergence_ratio: 10.0                 # (the latter from epoch 4 on)
    # spec 026 (specs/026-pose-limit/): also score the head on the run's own train images
    score_train_pose: true                 # spec 026 FR-003: V1 has no recorded train fit
    # spec 033 (specs/033-kept-model-v5/)
    train_images: disk                     # spec 031 loader: the 204,800 train images do not fit in memory

`configs/smpl_proc_v3/sample_repro034.yaml`:

    # spec 034 rule H0: the recorded 10-epoch control's prior samples (022 V1-short, 211/1024) drawn again, once per boot
    # and CPU before any prior sample of this slice; settings of sample_repro033.yaml; a harness check, not a result.
    # Run: strike-a-pose-eval sample --config configs/smpl_proc_v3/sample_repro034.yaml --checkpoint <V1-short run>/best.pt
    run_name: sample-v1short-repro034
    run_root: runs                         # git-ignored
    seed: 0
    dataset_dir: data/generated/smpl_proc_v3
    split_file: splits/smpl_proc_v3.json
    checkpoint: runs/ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-YYYYmmddTHHMMSSZ/best.pt   # placeholder: --checkpoint
    n_samples: 1024
    n_recon: 1024
    batch_size: 256
    iou_threshold: 0.075                   # 003 default (half the render ambient floor)
    figure_samples: 32

`configs/smpl_proc_v3/sample_k48v5_fresh034.yaml`:

    # spec 034 rule S: fresh prior samples of K48v5: 4 runs of n 1024 at sampling seeds 1 to 4, everything else as
    # sample_k48v5.yaml. Seed 0 is excluded on purpose: its count (341) is what led to this slice.
    # Run: strike-a-pose-eval sample --config configs/smpl_proc_v3/sample_k48v5_fresh034.yaml --checkpoint <run>/best.pt --seed 1
    run_name: sample-k48v5-fresh034
    run_root: runs                         # git-ignored
    seed: 1                                # sampling seed; the queue passes --seed 1, 2, 3, 4 (never 0)
    dataset_dir: data/generated/smpl_proc_v3
    split_file: splits/smpl_proc_v3.json
    checkpoint: runs/ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5-YYYYmmddTHHMMSSZ/best.pt   # placeholder: --checkpoint
    n_samples: 1024
    n_recon: 1024
    batch_size: 256
    iou_threshold: 0.075                   # 003 default (half the render ambient floor)
    figure_samples: 32

`configs/smpl_proc_v3/sample_k48b2_fresh034.yaml`:

    # spec 034 rule S: fresh prior samples of K48b2: 4 runs of n 1024 at sampling seeds 1 to 4, everything else as
    # sample_k48v5.yaml. Seed 0 is excluded on purpose: its count (341) is what led to this slice.
    # Run: strike-a-pose-eval sample --config configs/smpl_proc_v3/sample_k48b2_fresh034.yaml --checkpoint <run>/best.pt --seed 1
    run_name: sample-k48b2-fresh034
    run_root: runs                         # git-ignored
    seed: 1                                # sampling seed; the queue passes --seed 1, 2, 3, 4 (never 0)
    dataset_dir: data/generated/smpl_proc_v3
    split_file: splits/smpl_proc_v3.json
    checkpoint: runs/ae-l128-vae-beta0.2-pose-l0.03-k48b2-smpl_proc_v5-YYYYmmddTHHMMSSZ/best.pt   # placeholder: --checkpoint
    n_samples: 1024
    n_recon: 1024
    batch_size: 256
    iou_threshold: 0.075                   # 003 default (half the render ambient floor)
    figure_samples: 32

`configs/smpl_proc_v3/sample_k48b2.yaml`:

    # spec 034: seed-0 prior samples of K48b2 with the settings of V1 and K48v5 (n 1024, the same z), on smpl_proc_v3's
    # yardstick (area band [2642, 4662] px). Input of the round trip; rule S uses the fresh draws, not this one.
    # Run: strike-a-pose-eval sample --config configs/smpl_proc_v3/sample_k48b2.yaml --checkpoint <K48b2 run>/best.pt
    run_name: sample-k48b2-on-v3
    run_root: runs                         # git-ignored
    seed: 0
    dataset_dir: data/generated/smpl_proc_v3
    split_file: splits/smpl_proc_v3.json
    checkpoint: runs/ae-l128-vae-beta0.2-pose-l0.03-k48b2-smpl_proc_v5-YYYYmmddTHHMMSSZ/best.pt   # placeholder: --checkpoint
    n_samples: 1024
    n_recon: 1024
    batch_size: 256
    iou_threshold: 0.075                   # 003 default (half the render ambient floor)
    figure_samples: 32

`configs/smpl_proc_v3/probe_k48b2.yaml` (`probe_k48v5.yaml` with another `run_name` and placeholder):

    # spec 034: latent probe of K48b2 on smpl_proc_v3 (probe.yaml with another run_name): fitted and scored on the
    # same images as V1's and K48v5's probes; needed by the round trip.
    # Run: strike-a-pose-eval probe --config configs/smpl_proc_v3/probe_k48b2.yaml --checkpoint <K48b2 run>/best.pt
    run_name: probe-k48b2-on-v3
    run_root: runs                          # git-ignored
    seed: 0
    dataset_dir: data/generated/smpl_proc_v3
    split_file: splits/smpl_proc_v3.json
    checkpoint: runs/ae-l128-vae-beta0.2-pose-l0.03-k48b2-smpl_proc_v5-YYYYmmddTHHMMSSZ/best.pt   # placeholder: --checkpoint
    cache_dir: runs/probe-cache             # latents keyed by checkpoint/manifest/split SHA-256
    batch_size: 256                         # loading / encoding
    eval_splits: [val, test]                # val: selection + report; test: scored once
    targets: [joints_world, joints_cam, yaw, smpl_pose]
    ridge_lambdas: [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]   # penalty lambda * n, standardized latents
    mlp_hidden: [256, 256]
    mlp_epochs: 100
    mlp_batch_size: 256
    mlp_lr: 0.001                           # Adam, cosine decay to 0 per step
    mlp_weight_decays: [0.0, 0.0001, 0.001] # chosen on val
    pose_pca_ks: [8, 16]                    # oracle references (PCA of the true joints, as 003)
    random_encoder_control: true            # same probes on an untrained, seeded encoder
    figure_split: val
    figure_samples: 6

`configs/smpl_proc_v3/roundtrip_k48b2.yaml`:

    # spec 034: probe round trip (spec 016) of K48b2's seed-0 sample run, shuffled-pose control on; V1's settings.
    # Run: strike-a-pose-eval round-trip --config configs/smpl_proc_v3/roundtrip_k48b2.yaml --sample-run SAMPLE --probe-run PROBE
    run_name: roundtrip-k48b2-on-v3
    run_root: runs                         # git-ignored
    seed: 0
    sample_run: runs/sample-k48b2-on-v3-YYYYmmddTHHMMSSZ   # placeholder: --sample-run
    probe_run: runs/probe-k48b2-on-v3-YYYYmmddTHHMMSSZ     # placeholder: --probe-run
    smpl_model_path: assets/smpl/SMPL_NEUTRAL.npz
    calibration_percentile: 5.0
    control: true
    figure_samples: 8

Glob safety: no run name used by the queue, followed by `-202`, is a prefix of another run name.

## Queue (`docs/campaign-scripts/beta034_queue.sh`; full text, POSIX `sh`)

Built from `kept033_queue.sh`. Unchanged helpers: `memcheck`, `peak`, `stale`, `selected`, `gen`, `c0`, `finished`.
What is new:

- **H0 is tied to the machine.** `h0` looks up "boot id | CPU model | kernel" in `data/beta034_h0.tsv`. If this
  machine state has no line, it draws the control again. It is called just before the first prior sample of
  every group, so tasks that only train do not pay for it. An older run can never answer for this boot:
  the check demands a new run directory. A crash of the sampler is reported as a crash, not as a rule result.
- **`data/beta034_steps.tsv`** gets one line at the start and one at the end of every heavy step, with the
  boot id, CPU model and kernel. A step without an end line was killed. Read together with `sessions` in
  the run's `run_info.json`, it says which epochs ran on which machine.
- **`k0`** draws K48v5's fresh samples before any training, and only from the recorded `best.pt` (SHA-256).
- **No B0** (spec finding 8).

Remove the 4-space Markdown indent; heredoc bodies and `EOF` then start at column 0.

    #!/bin/sh
    # Spec 034 beta 0.2 on v5 (specs/034-beta-up-v5/). Order: C0 (the pixels of smpl_proc_v3 and smpl_proc_v5 are the
    # recorded ones); H0 (the sampler reproduces the recorded 10-epoch control, 211/1024), tied to this boot and CPU and
    # repeated whenever either changes, always before prior samples are drawn; K0 (4 x 1024 fresh prior samples of K48v5
    # at sampling seeds 1 to 4, first because its best.pt lives only in runs/); arm K48b2 = K48v5's config with beta 0.2
    # (15 epochs = 48000 steps, seed 0, disk loader); then the same 4 x 1024 fresh samples of K48b2, its seed-0 samples,
    # probe and round trip, all on smpl_proc_v3 (smpl_proc_v5's train split is never loaded by an eval step).
    # About 8 h: four or five (at most six) tracked tasks.
    # Run as ONE tracked background task (timeout 2 h); keep the session active; run nothing else meanwhile.
    # Copy to data/beta034_queue.sh; run: sh data/beta034_queue.sh >> data/beta034_queue.log 2>&1
    # Idempotent: finished steps are skipped; a generation killed part-way (manifest not complete) is redone with
    # --overwrite; unfinished training resumes from checkpoint.pt (saved every epoch; the train images are repacked
    # each session); a training dir killed before its first checkpoint, or an evaluation dir without its result
    # file, is moved to runs/stale034/ and restarted fresh (not counted as OOM). The probe cannot resume: it starts
    # only in the first PROBE_LATEST_S seconds of a task.
    # data/beta034_steps.tsv records, per step start and end: time, boot id, CPU model, kernel, step, detail.
    # Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
    cd /home/user/strike-a-pose
    mkdir -p data
    exec 9> data/smpl_queue.lock
    flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
    T0=$(date +%s)
    U="uv run --locked"
    MEM_NEED_MB=9728     # as 030 to 033 (K48v5 peak 6618.3 MB, sample 5331.2 MB)
    DISK_NEED_MB=17408   # the 9600 MiB train-image pack + a regenerated smpl_proc_v5 (4.7 GB) + headroom
    PROBE_LATEST_S=3600  # 033: probe 2403 s + round trip 728 s = 3131 s, with 15 % on top, inside the 7200 s task
    BOOT=$(cat /proc/sys/kernel/random/boot_id)
    CPU=$(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo)
    KERNEL=$(uname -r)
    LAUNCH="$BOOT-$$"    # resume guard per queue launch (as spec 030 decision 5)
    SEEDS="1 2 3 4"      # spec 034 rule S: sampling seeds of the fresh draws; never 0 (K48v5's 341 was seen at seed 0)
    STEPS=data/beta034_steps.tsv
    H0OK=data/beta034_h0.tsv
    c3=configs/smpl_proc_v3
    c5=configs/smpl_proc_v5
    V3=data/generated/smpl_proc_v3
    V5=data/generated/smpl_proc_v5
    SP3=splits/smpl_proc_v3.json
    SP5=splits/smpl_proc_v5.json
    PIX3=df56a6425851fae85ce593d54fd053521dcf746d884fcd30037d6eabd8e2d59e   # V1's dataset.checksums_sha256 (the pixels)
    PIX5=79b3433aa32f28cd4e1d2d91631bae69499b435f74d9448a049040f7b3851eb0   # K48v5's dataset.checksums_sha256
    N=ae-l128-vae-beta0.2-pose-l0.03-k48b2-smpl_proc_v5
    K=ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5
    S=ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3
    FN=sample-k48b2-fresh034
    FK=sample-k48v5-fresh034
    SN=sample-k48b2-on-v3
    SR=sample-v1short-repro034
    PN=probe-k48b2-on-v3
    RN=roundtrip-k48b2-on-v3
    K_REC=docs/results/033-kept-model-v5/sample-k48v5-on-v3-20261222T044056Z
    S_REC=docs/results/022-head-on-z/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z
    TRAIN_BASE=5020624   # training code of the 031 disk loader (guard base since 031)
    latest() { ls -d runs/$1-202[0-9]* 2>/dev/null | sort | tail -1; }
    log() { echo "[$(date -u +%H:%M:%S)] $*"; }
    mark() { printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$BOOT" "$CPU" "$KERNEL" "$1" "$2" >> $STEPS; }  # $1 step, $2 detail
    memstop() { log "MEMORY_STOP $*"; exit 0; }
    memcheck() {  # $1 what starts next; low memory before a launch is another job's, not an OOM
      avail=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
      [ "${avail:-0}" -ge "$MEM_NEED_MB" ] && return 0
      log "QUEUE_INCOMPLETE: MemAvailable ${avail:-?} MB < $MEM_NEED_MB MB before $1 (memory held by another job; not an OOM)"
      exit 1
    }
    peak() {  # $1 run dir with run_info.json: log its peak RSS (informational)
      p=$($U python -c "import json;print(json.load(open('$1/run_info.json')).get('peak_rss_mb') or 0)" 2>/dev/null)
      log "peak_rss_mb $1 ${p:-?} (need $MEM_NEED_MB)"
    }
    stale() {  # $1 run dir, $2 the file it lacks: keep it out of the way and start fresh
      mkdir -p runs/stale034 && mv "$1" runs/stale034/ && log "STALE $1 had no $2; moved to runs/stale034/; starting fresh (not counted as OOM)"
    }
    selected() {  # $1 finished train run dir -> its scored checkpoint path
      ck=$($U python -c "import json;print(json.load(open('$1/metrics.json'))['selection']['checkpoint'])" 2>/dev/null)
      [ -n "$ck" ] && [ -f "$1/$ck" ] && echo "$1/$ck"
    }
    gen() {  # $1 generator config, $2 dataset dir: not resumable; a missing or incomplete dataset is regenerated
      if [ -f $2/manifest.json ] && grep -q '"complete": true' $2/manifest.json; then return 0; fi
      memcheck "generation of $2"
      ow=""
      if [ -e $2 ]; then ow="--overwrite"; log "STALE $2 incomplete (generation killed part-way); regenerating with --overwrite"; fi
      log "start generation $2"; $U strike-a-pose-data generate --config $1 --seed 0 $ow; rc=$?
      [ "$rc" = 137 ] && memstop "generation of $2 killed (exit 137)"
      [ "$rc" != 0 ] && { log "QUEUE_INCOMPLETE: generation of $2 exit $rc"; exit 1; }
      return 0
    }
    c0() {  # spec 034 rule C0; $1 dataset dir, $2 committed split, $3 recorded checksums.json SHA-256, $4 train poses
      $U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$2'));sys.exit(0 if h(m('$1'))==s['manifest_content_sha256'] and s['counts']['train']['poses']==$4 else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: C0: $2 does not pin the generated $1 (or has not $4 train poses)"; exit 1; }
      [ "$(sha256sum $1/checksums.json | cut -d' ' -f1)" = "$3" ] || { log "QUEUE_INCOMPLETE: C0 PIXELS_DIFFER ($1/checksums.json is not the recorded $3); the lead rules"; exit 1; }
    }
    h0() {  # spec 034 rule H0: V1-short's recorded prior samples, counts and area band exact, once per boot and CPU
      key="$BOOT|$CPU|$KERNEL"
      if [ -f $H0OK ] && cut -f1 $H0OK | grep -qxF "$key"; then return 0; fi
      t=$(latest $S)
      if [ -z "$t" ] || [ ! -f "$t/best.pt" ]; then log "H0 not checked: no V1-short best.pt in runs/"; return 0; fi
      old=$(latest $SR)
      memcheck "$SR"
      log "start $SR (boot $BOOT, $CPU)"; mark "$SR" start
      $U strike-a-pose-eval sample --config $c3/sample_repro034.yaml --checkpoint "$t/best.pt"; rc=$?
      mark "$SR" "end rc=$rc"
      [ "$rc" = 137 ] && memstop "$SR killed (exit 137)"
      e=$(latest $SR)
      [ "$rc" != 0 ] && { log "QUEUE_INCOMPLETE: $SR exit $rc (a crash, not a rule result; read the traceback)"; exit 1; }
      # an older run must never answer for this boot
      [ -n "$e" ] && [ "$e" != "$old" ] || { log "QUEUE_INCOMPLETE: $SR left no new run dir"; exit 1; }
      if $U python - "$e/samples.json" "$S_REC/samples.json" >/dev/null 2>&1 <<'EOF'
    import json
    import sys
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    keys = ("n", "fail_empty", "fail_area", "fail_components")
    same = all(a["sets"][s][k] == b["sets"][s][k] for s in ("vae_prior", "vae_recon_val") for k in keys)
    ok = same and a["criteria"] == b["criteria"] and a["checkpoint"]["sha256"] == b["checkpoint"]["sha256"]
    sys.exit(0 if ok else 1)
    EOF
      then printf '%s\t%s\n' "$key" "$e" >> $H0OK; log "H0 REPRODUCED ($e, boot $BOOT, $CPU)"; return 0; fi
      if grep -qsF "$BOOT" data/repro034.override; then  # the ruling names the boot it is for
        log "H0 NOT_REPRODUCED ($e); lead ruling in data/repro034.override: going on (provisional)"
        printf '%s\t%s\n' "$key" "$e NOT_REPRODUCED" >> $H0OK
        return 0
      fi
      log "QUEUE_INCOMPLETE: H0 NOT_REPRODUCED ($e against $S_REC, boot $BOOT, $CPU); the lead rules before any prior sample"
      exit 1
    }
    train() {  # $1 config, $2 run_name prefix
      d=$(latest "$2")
      if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
      if [ -n "$d" ] && [ -f "$d/metrics.json" ]; then return 0; fi
      if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then stale "$d" checkpoint.pt; d=""; fi
      memcheck "$2"
      if [ -z "$d" ]; then log "start $2"; mark "$2" "start new"; $U strike-a-pose-train --config "$1"; rc=$?
      else
        # OOM guard: a second failed resume of the same run in the same queue launch -> terminal stop (per launch, as spec 030).
        if [ -f "$d/resume_tried" ] && [ "$(cat "$d/resume_tried")" = "$LAUNCH" ]; then memstop "$d unfinished after a resume (likely OOM)"; fi
        echo "$LAUNCH" > "$d/resume_tried"; log "resume $d"; mark "$2" "start resume"; $U strike-a-pose-train --resume "$d"; rc=$?
      fi
      mark "$2" "end rc=$rc"
      [ "$rc" = 137 ] && memstop "$2 trainer killed (exit 137)"
      [ "$rc" != 0 ] && log "train exit $rc for $2"
      d=$(latest "$2"); [ -n "$d" ] && [ -f "$d/metrics.json" ] && peak "$d"
    }
    finished() {  # $1 run_name prefix, $2 result file: done, else a dir without the file is moved away
      e=$(latest "$1")
      [ -n "$e" ] && [ -f "$e/$2" ] && return 0
      [ -n "$e" ] && stale "$e" "$2"
      return 1
    }
    seedrun() {  # $1 run_name prefix, $2 sampling seed -> the finished sample run with that seed (run_info.json is written last)
      for e in runs/$1-202[0-9]*; do
        [ -f "$e/samples.json" ] && [ -f "$e/run_info.json" ] && grep -qE "^  \"seed\": $2,?\$" "$e/run_info.json" && { echo "$e"; return 0; }
      done
      return 1
    }
    allseeds() { for s in $SEEDS; do seedrun "$1" "$s" >/dev/null || return 1; done; }
    fresh() {  # spec 034 rule S: $1 run_name prefix, $2 config, $3 checkpoint; one run per sampling seed, H0 of this boot first
      allseeds "$1" && return 0
      h0
      for s in $SEEDS; do
        seedrun "$1" "$s" >/dev/null && continue
        memcheck "$1 seed $s"
        log "start $1 seed $s on $3"; mark "$1" "start seed=$s"
        $U strike-a-pose-eval sample --config $2 --checkpoint "$3" --seed "$s"; rc=$?
        mark "$1" "end seed=$s rc=$rc"
        [ "$rc" = 137 ] && memstop "$1 seed $s killed (exit 137)"
        [ "$rc" != 0 ] && { log "sample exit $rc ($1 seed $s)"; return 1; }
      done
      return 0
    }
    k0() {  # spec 034 step K0: fresh samples of the comparison model, before any training
      allseeds $FK && return 0
      k=$(latest $K); ck=""
      [ -n "$k" ] && [ -f "$k/metrics.json" ] && ck=$(selected "$k")
      want=$($U python -c "import json;print(json.load(open('$K_REC/samples.json'))['checkpoint']['sha256'])" 2>/dev/null)
      if [ -z "$ck" ] || [ -z "$want" ] || [ "$(sha256sum "$ck" | cut -d' ' -f1)" != "$want" ]; then
        if [ -f data/nofresh034.override ]; then log "K0 not drawn: K48v5's recorded best.pt is not in runs/; lead ruling in data/nofresh034.override: going on"; return 0; fi
        log "QUEUE_INCOMPLETE: K0: K48v5's recorded best.pt is not in runs/ (missing or another file); the lead rules before any training"
        exit 1
      fi
      fresh $FK $c3/sample_k48v5_fresh034.yaml "$ck" || { log "QUEUE_INCOMPLETE: K0 failed (see the sample exit line); no training before it is done"; exit 1; }
      log "K0 done: K48v5 sampled at seeds $SEEDS"
    }
    evaluate() {  # K48b2's scored weights: fresh samples (rule S), seed-0 samples, probe, round trip; all on smpl_proc_v3
      n=$(latest $N)
      if [ -z "$n" ] || [ ! -f "$n/metrics.json" ]; then log "skip evaluation: no finished $N"; return 0; fi
      ck=$(selected "$n")
      [ -n "$ck" ] || { log "QUEUE_INCOMPLETE: scored weights of $n missing"; exit 1; }
      fresh $FN $c3/sample_k48b2_fresh034.yaml "$ck" || return 0
      if ! finished $SN run_info.json; then
        h0
        memcheck "$SN"
        log "start $SN on $ck"; mark "$SN" start; $U strike-a-pose-eval sample --config $c3/sample_k48b2.yaml --checkpoint "$ck"; rc=$?
        mark "$SN" "end rc=$rc"
        [ "$rc" = 137 ] && memstop "$SN killed (exit 137)"
        [ "$rc" != 0 ] && { log "sample exit $rc"; return 0; }
      fi
      if ! finished $PN metrics.json; then
        used=$(($(date +%s) - T0))
        [ "$used" -gt "$PROBE_LATEST_S" ] && { log "QUEUE_INCOMPLETE: $used s used, too late to start the probe in this task; start the next task (expected, not a failure)"; exit 1; }
        memcheck "$PN"
        log "start $PN on $ck"; mark "$PN" start; $U strike-a-pose-eval probe --config $c3/probe_k48b2.yaml --checkpoint "$ck"; rc=$?
        mark "$PN" "end rc=$rc"
        [ "$rc" = 137 ] && memstop "$PN killed (exit 137)"
        [ "$rc" != 0 ] && { log "probe exit $rc"; return 0; }
      fi
      if ! finished $RN samples.json; then
        memcheck "$RN"
        log "start $RN"; mark "$RN" start; $U strike-a-pose-eval round-trip --config $c3/roundtrip_k48b2.yaml --sample-run "$(latest $SN)" --probe-run "$(latest $PN)"; rc=$?
        mark "$RN" "end rc=$rc"
        [ "$rc" = 137 ] && memstop "$RN killed (exit 137)"
        [ "$rc" != 0 ] && log "round-trip exit $rc"
      fi
      return 0
    }
    # preflight (spec 034 FR-002): every check before any compute
    memcheck "the preflight"
    for n in train eval data; do
      ps -eo cmd | grep -q "[s]trike-a-pose-$n" && { log "QUEUE_INCOMPLETE: a strike-a-pose-$n process is already running (one owner per heavy job)"; exit 1; }
    done
    free_mb=$(df -Pm . | awk 'NR==2{print $4}')
    [ "${free_mb:-0}" -ge "$DISK_NEED_MB" ] || { log "QUEUE_INCOMPLETE: ${free_mb:-?} MB disk free < $DISK_NEED_MB MB"; exit 1; }
    git ls-files --error-unmatch $SP3 $SP5 >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP3 or $SP5 is not committed"; exit 1; }
    grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
    $U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 034 configs missing or wrong (block B first)"; exit 1; }
    import dataclasses
    import sys
    from strike_a_pose.eval import probe_config, roundtrip_config, sample_config
    from strike_a_pose.train.config import load_config
    c3, c5 = "configs/smpl_proc_v3/", "configs/smpl_proc_v5/"
    k = load_config(c5 + "ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml")
    n = load_config(c5 + "ae_l128_vae_beta0.2_pose_l0.03_k48b2.yaml")
    ok = n == dataclasses.replace(k, run_name="ae-l128-vae-beta0.2-pose-l0.03-k48b2-smpl_proc_v5", beta=0.2)
    ok = ok and (k.beta, k.epochs, k.seed, k.train_images, k.select_weights) == (0.1, 15, 0, "disk", "best_val")
    s = sample_config.load_config(c3 + "sample_k48v5.yaml")
    drop = dict(run_name="x", checkpoint="x")
    for f, seed in (("sample_k48b2", 0), ("sample_repro034", 0), ("sample_k48v5_fresh034", 1), ("sample_k48b2_fresh034", 1)):
        ok = ok and dataclasses.replace(sample_config.load_config(c3 + f + ".yaml"), **drop) == dataclasses.replace(s, seed=seed, **drop)
    p, q = (probe_config.load_config(c3 + f) for f in ("probe_k48v5.yaml", "probe_k48b2.yaml"))
    ok = ok and dataclasses.replace(p, **drop) == dataclasses.replace(q, **drop)
    r, t = (roundtrip_config.load_config(c3 + f) for f in ("roundtrip_k48v5.yaml", "roundtrip_k48b2.yaml"))
    drop = dict(run_name="x", sample_run="x", probe_run="x")
    ok = ok and dataclasses.replace(r, **drop) == dataclasses.replace(t, **drop)
    sys.exit(0 if ok else 1)
    EOF
    git diff --quiet HEAD -- src/ uv.lock pyproject.toml configs/ splits/ || { log "QUEUE_INCOMPLETE: src/, configs/, splits/ or lock files dirty (commit or stash first)"; exit 1; }
    # spec 034 FR-003: training code and dependencies identical to the 031 disk loader (guard base 5020624)
    git diff --quiet $TRAIN_BASE HEAD -- src/strike_a_pose/train uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: training code or dependencies changed since $TRAIN_BASE (spec 034 FR-003)"; exit 1; }
    [ -f "$K_REC/samples.json" ] && [ -f "$S_REC/samples.json" ] || { log "QUEUE_INCOMPLETE: reference record $K_REC or $S_REC missing"; exit 1; }
    [ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
    has() { e=$(latest $1); [ -n "$e" ] && [ -f "$e/$2" ]; }
    pending() {
      d=$(latest $N); [ -n "$d" ] && [ -f "$d/aborted.json" ] && return 1
      allseeds $FK || [ -f data/nofresh034.override ] || return 0
      has $N metrics.json && allseeds $FN && has $SN run_info.json && has $PN metrics.json && has $RN samples.json && return 1
      return 0
    }
    mark queue "launch $$ commit $(git rev-parse --short HEAD)"
    log "boot $BOOT, $CPU, $KERNEL"
    pass=0
    while [ $pass -lt 2 ]; do
    pass=$((pass+1)); log "pass $pass"
    gen $c3/generate.yaml $V3
    c0 $V3 $SP3 $PIX3 6400
    k0
    gen $c5/generate.yaml $V5
    c0 $V5 $SP5 $PIX5 25600
    train $c5/ae_l128_vae_beta0.2_pose_l0.03_k48b2.yaml $N
    evaluate
    pending || break
    done
    pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
    log "QUEUE_DONE"

Designer's checks of this text (2026-12-22): `sh -n` passes. The whole script ran in a scratch clone with the
real manifests, splits, records and preflight, and with stand-ins for the `strike-a-pose-*` commands. Seen
there: the full path to `QUEUE_DONE` with one resumed training; a second launch does nothing; a new boot
with two fresh runs missing repeats H0 and draws only those two; a sampler that does not reproduce stops the queue;
an override that names another boot does not count; a missing K48v5 checkpoint stops the queue before training. No
real training or sampling was run.

## Time and memory

Measured in 033: mean epoch 1,248.7 s (1,108.5 to 1,557.7), load 316 to 514 s per session, `sample` 157 to 220 s,
probe 2,403 s, round trip 728 s.

| Step | Estimate |
|---|---|
| Preflight and C0, all launches | about 5 min |
| H0, once per boot | about 3 min each (3 to 9 min) |
| K0, four runs | 11 to 15 min |
| K48b2 load, 4 or 5 sessions | 21 to 43 min |
| K48b2, 15 epochs | about 312 min (277 to 390) |
| Partial epochs lost at task ends | 15 to 60 min |
| Train fit and scoring | about 5 min |
| Fresh samples (four) and seed 0 | 13 to 18 min |
| Probe and round trip | 40 to 55 min |
| Total | about 7.5 to 9 h (up to 10 h on a slow machine) |

At the mean rate: task 1 runs H0, K0 and epochs 1 to 4; task 2 epochs 5 to 9; task 3 epochs 10 to 14; task 4
epoch 15, scoring, all samples, and the probe if it can start in the first 3,600 s; else task 5 runs the
probe and the round trip. **Four or five tasks expected, at most six.** A task that ends with "too late to
start the probe" is the expected path. If the sixth task ends without the probe or the round trip, they are
dropped and S, P and Q stand. A fresh container first needs runbook steps 2 to 5 in a task of its own (not
counted), and K48v5's `best.pt` would then be gone (spec, INCOMPLETE).

Memory: K48b2 about 6.2 to 6.7 GB (K48v5 6,618.3 MB; beta changes nothing here), `sample` 5.3 GB, `probe` 1.5 GB,
`round-trip` 2.6 GB. Guard 9,728 MB. Disk: the 9,600 MiB pack in K48b2's run directory during each session.

## Run (block C; one owner)

`cp docs/campaign-scripts/beta034_queue.sh data/`, then ONE tracked background command
(`run_in_background: true`, `timeout: 7200000`):

    cd /home/user/strike-a-pose && sh data/beta034_queue.sh >> data/beta034_queue.log 2>&1

Before each launch: `free -m` (available >= 9,728 MB), `df -h .` (>= 17 GB), `flock -n
data/smpl_queue.lock true` exits 0, `git status --short` empty (the handoff file too: the run records store the
dirty flag), no `strike-a-pose-*` process and no queue shell. Run nothing else meanwhile, tests included.
Do not type a command that contains `strike-a-pose-train`, `-eval` or `-data` in the shell that launches the queue: the
preflight would take it for a running job.

When a task ends without `QUEUE_DONE`, launch the same command again at once, except on these lines, which
go to the lead with the file they name: `C0`, `H0 NOT_REPRODUCED`, `K0`, `MEMORY_STOP`, `MemAvailable`, a crash of the
sampler, or a sixth task without `QUEUE_DONE`. `QUEUE_DONE` after an `ABORTED` line means INCOMPLETE. Only the lead
writes `data/repro034.override` (it must contain the boot id) or `data/nofresh034.override`.

After task 1, read K48v5's four fresh counts from their `samples.json` and give the lead the reading R.

## Results

Copy into `docs/results/034-beta-up-v5/` (never `.pt`, never `train_images.u8`):

- K48b2: `config.yaml history.csv metrics.json recon_val.png run_info.json`;
- every `sample-v1short-repro034-*`, the four `sample-k48v5-fresh034-*`, the four `sample-k48b2-fresh034-*` and
  `sample-k48b2-on-v3-*`: `config.yaml run_info.json samples.json samples.png`;
- `probe-k48b2-on-v3-*`: `config.yaml metrics.json run_info.json` and its two figures;
- `roundtrip-k48b2-on-v3-*`: `config.yaml run_info.json samples.json round_trip.png round_trip_iou.png
  round_trip_per_image.json`;
- `data/beta034_steps.tsv`.

Then, with nothing else running (tried by the designer in a scratch clone on copies of 033's K48v5 records
standing in for K48b2, with changed counts and scores: every decision row, the MARGINAL paths, a missing
fresh run, the no-baseline path and a machine without H0 gave the expected line):

    uv run --locked python - <<'EOF'
    import csv, glob, hashlib, json, re, statistics
    R34 = "docs/results/034-beta-up-v5"
    R33 = "docs/results/033-kept-model-v5"
    R21 = "docs/results/021-generative-pose-vae"
    V1_REC = R21 + "/ae-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T023050Z"
    V1_RT = R21 + "/roundtrip-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T151454Z/samples.json"
    K_REC = R33 + "/ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5-20261221T220833Z"
    K_S0 = R33 + "/sample-k48v5-on-v3-20261222T044056Z/samples.json"
    K_RT = R33 + "/roundtrip-k48v5-on-v3-20261222T052508Z/samples.json"
    K_PROBE = R33 + "/probe-k48v5-on-v3-20261222T044502Z/metrics.json"
    S_REC = "docs/results/022-head-on-z/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z/samples.json"
    STEPS, LOG = R34 + "/beta034_steps.tsv", "data/beta034_queue.log"
    S_BAR, S_UNIT = 9.0, 4.5  # points
    M, U = 4.2, 2.09  # mm
    L2_MSE = {"test": (0.0016472 + 0.00165959) / 2, "val": (0.00166906 + 0.00168247) / 2}
    one = lambda p: (sorted(glob.glob(p)) or [None])[-1]
    js = lambda p: json.load(open(p))
    hist = lambda d: list(csv.DictReader(open(d + "/history.csv")))
    head = lambda m, s: m["splits"][s]["pose_head"]["mpjpe_mm"]
    mse = lambda m, s: m["splits"][s]["image"]["ae"]["image_mse"]
    n_valid = lambda s: s["n"] - s["fail_empty"] - s["fail_area"] - s["fail_components"]
    KEYS = ("n", "fail_empty", "fail_area", "fail_components")
    v1, k = js(V1_REC + "/metrics.json"), js(K_REC + "/metrics.json")
    assert (head(v1, "test"), mse(v1, "test")) == (64.8024, 0.00169166)
    assert (head(k, "test"), mse(k, "test")) == (51.8941, 0.00146938)
    rt1, rtk, k0 = js(V1_RT), js(K_RT), js(K_S0)
    c1, ck0 = n_valid(rt1["sets"]["vae_prior"]), n_valid(k0["sets"]["vae_prior"])
    assert (c1, ck0) == (426, 341)
    V1_PCT = 100 * c1 / 1024
    label = []
    # H0: every repeat, and that each boot that drew samples has one
    for d in sorted(glob.glob(f"{R34}/sample-v1short-repro034-202*")):
        a, b, i = js(d + "/samples.json"), js(S_REC), js(d + "/run_info.json")
        ok = a["criteria"] == b["criteria"] and all(a["sets"][s][x] == b["sets"][s][x] for s in b["sets"] for x in KEYS)
        print("H0", "REPRODUCED" if ok else "NOT_REPRODUCED", i["started_utc"], i["env"]["cpu_model"], "every float equal too:", a["sets"] == b["sets"])
        if not ok:
            label.append("provisional (sampler not reproduced)")
    steps = [ln.rstrip("\n").split("\t") for ln in open(STEPS)] if glob.glob(STEPS) else []
    machine = lambda r: (r[1], r[2], r[3])
    for st in sorted({r[4] for r in steps if r[4] != "queue"}):
        print("  step", st, [(r[0], r[1][:8], r[2][-7:], r[5]) for r in steps if r[4] == st])
    okb = {machine(r) for r in steps if r[4] == "sample-v1short-repro034" and r[5] == "end rc=0"}
    drew = {machine(r) for r in steps if r[4] in ("sample-k48v5-fresh034", "sample-k48b2-fresh034", "sample-k48b2-on-v3")}
    print("H0 machines that drew samples:", len(drew), "without an H0 run:", len(drew - okb))
    if not steps or drew - okb:
        label.append("sampler not checked on every machine")


    def fresh(prefix, sha):
        """Sampling seed -> samples.json of the finished fresh runs; the checkpoint and the yardstick must be the right ones."""
        out = {}
        for d in sorted(glob.glob(f"{R34}/{prefix}-202*")):
            s, i = js(d + "/samples.json"), js(d + "/run_info.json")
            assert s["checkpoint"]["sha256"] == sha and s["criteria"] == k0["criteria"], d
            assert i["seed"] in (1, 2, 3, 4) and i["seed"] not in out and s["sets"]["vae_prior"]["n"] == 1024, d
            out[i["seed"]] = s
        return out


    def pooled(name, runs, recon):
        cs = [n_valid(runs[s]["sets"]["vae_prior"]) for s in (1, 2, 3, 4)]
        fails = {x: sum(runs[s]["sets"]["vae_prior"][x] for s in runs) for x in KEYS[1:]}
        p = sum(cs) / 4096
        print(name, "fresh valid", cs, "sum", sum(cs), "/ 4096 =", 100 * p, "% | sd over seeds", statistics.stdev(cs), "binomial", (1024 * p * (1 - p)) ** 0.5, "|", fails)
        print("   val reconstructions equal in all four runs", "and to the seed-0 record:", all(runs[s]["sets"]["vae_recon_val"] == recon for s in runs))
        return 100 * p


    fk = fresh("sample-k48v5-fresh034", k0["checkpoint"]["sha256"])
    K_PCT = pooled("K48v5", fk, k0["sets"]["vae_recon_val"]) if len(fk) == 4 else None
    if K_PCT is not None:
        print("R (reading, no rule)", "FALL_HOLDS" if K_PCT - V1_PCT <= -S_UNIT else "FALL_SHRINKS", "| K48v5 fresh - V1", K_PCT - V1_PCT, "pts | fresh - its own seed 0", K_PCT - 100 * ck0 / 1024)
    nd = one(f"{R34}/ae-l128-vae-beta0.2-pose-l0.03-k48b2-smpl_proc_v5-202*")
    S = P = Q = "INCOMPLETE"
    if nd is not None and glob.glob(nd + "/metrics.json"):
        n, hn, hk, h1 = js(nd + "/metrics.json"), hist(nd), hist(K_REC), hist(V1_REC)
        t = n["training"]
        print("K48b2", nd, "steps", t["steps"], "poses", t["train_poses"], "selection", n["selection"], "\n  split sha ok",
              n["dataset"]["split_file_sha256"] == hashlib.sha256(open("splits/smpl_proc_v5.json", "rb").read()).hexdigest())
        dp = head(n, "test") - head(k, "test")
        P = "POSE_LOST" + (" MARGINAL" if dp < M + U else "") if dp >= M else "POSE_HELD" if dp <= U else "UNCLEAR"
        print("P", P, "| dP", dp, "test", head(n, "test"), "K48v5", head(k, "test"), "V1", head(v1, "test"), "| val", head(n, "val"), head(n, "val") - head(k, "val"))
        m = mse(n, "test")
        q, q1 = m / mse(k, "test"), m / mse(v1, "test")
        Q = "SHARP_HELD" if q <= 1.05 else "SHARP_PAID" if q1 <= 1 else "SHARP_LOST" + (" MARGINAL" if q1 <= 1.05 else "")
        print("Q", Q, "| test MSE", m, "ratio to K48v5", q, "to V1", q1, "| val", mse(n, "val"), mse(n, "val") / mse(k, "val"))
        fn = fresh("sample-k48b2-fresh034", js(one(f"{R34}/sample-k48b2-on-v3-202*") + "/samples.json")["checkpoint"]["sha256"]) if one(f"{R34}/sample-k48b2-on-v3-202*") else {}
        s0 = js(one(f"{R34}/sample-k48b2-on-v3-202*") + "/samples.json") if fn else None
        N_PCT = None
        if len(fn) == 4 and K_PCT is not None:
            N_PCT, base = pooled("K48b2", fn, s0["sets"]["vae_recon_val"]), K_PCT
        elif s0 and len(fk) == 0:
            N_PCT, base = 100 * n_valid(s0["sets"]["vae_prior"]) / 1024, 100 * ck0 / 1024
            label.append("no fresh baseline (seed 0, n 1024; never better than MARGINAL)")
        if N_PCT is not None:
            ds = N_PCT - base
            weak = len(fk) != 4
            if ds >= S_BAR:
                S = "VALID_UP" + (" MARGINAL" if weak or ds < S_BAR + S_UNIT or N_PCT < V1_PCT + S_UNIT else "")
            elif ds <= -S_BAR:
                S = "VALID_DOWN" + (" MARGINAL" if weak or ds > -(S_BAR + S_UNIT) else "")
            else:
                S = "VALID_SAME" if abs(ds) <= S_UNIT else "UNCLEAR"
            print("S", S, "; ".join(label), "| K48b2", N_PCT, "% K48v5", base, "% dS", ds, "pts | against V1", V1_PCT, "%:", N_PCT - V1_PCT)
            print("D8 seed 0, the same z for all: K48b2", n_valid(s0["sets"]["vae_prior"]), "K48v5", ck0, "V1", c1, "of 1024")
            print("D3 seed 0 sets:", s0["sets"], "\n   K48v5", k0["sets"])
        fit, fitk = n["train_fit"]["pose_head"]["mpjpe_mm"], k["train_fit"]["pose_head"]["mpjpe_mm"]
        print("D1 train fit", fit, "gap", head(n, "test") - fit, "| K48v5", fitk, head(k, "test") - fitk)
        print("D2 same epoch (K48b2, K48v5): train_pose / train_recon / train_kl / val_loss")
        for a, b in zip(hn, hk):
            print("  ", a["epoch"], [(float(a[c]), float(b[c])) for c in ("train_pose", "train_recon", "train_kl", "val_loss")])
        print("   rows", len(hn), "lr equal:", [a["lr"] for a in hn] == [b["lr"] for b in hk])
        kl, klk, kl1 = (float(h[-1]["train_kl"]) for h in (hn, hk, h1))
        print("D4 final train KL", kl, "K48v5", klk, "V1", kl1, "| ledger line (-0.29 pts / nat) from V1:", V1_PCT - 0.29 * (kl - kl1))
        info = js(nd + "/run_info.json")
        es = [float(a["epoch_s"]) for a in hn]
        loads = re.findall(r"loaded train 204800 / val 6400 images \((\d+) s\)", open(LOG).read()) if glob.glob(LOG) else []
        print("D6 peak RSS", info["peak_rss_mb"], "mean epoch_s", sum(es) / len(es), min(es), max(es), "loads", loads,
              "sessions", [s["start_epoch"] for s in info["sessions"]], "train wall", info["train_wall_s"], "run wall", info["wall_s"])
        rd, pd = one(f"{R34}/roundtrip-k48b2-on-v3-202*"), one(f"{R34}/probe-k48b2-on-v3-202*")
        rt = js(rd + "/samples.json") if rd else None
        mg = lambda x: 100 * (x["plausible_fraction"] - x["control_plausible_fraction"])
        if rt:
            for x in ("vae_prior", "vae_recon_val", "real_test"):
                print("D5 round trip", x, "plausible / control / margin:", [(w, a["plausible_fraction"], a["control_plausible_fraction"], mg(a))
                      for w, a in ((w, r["sets"][x]["round_trip"]) for w, r in (("K48b2", rt), ("K48v5", rtk), ("V1", rt1)))])
            print("   tau", [r["round_trip_criteria"]["calibration"]["tau"] for r in (rt, rtk, rt1)], "refit matches", rt["round_trip_criteria"]["probe"]["refit"]["matches"])
        if pd:
            pj = lambda f, x: [js(f)["splits"][x]["targets"]["joints_world"][w]["mpjpe_mm"] for w in ("ridge", "mlp")]
            print("D5 probe joints_world [ridge, mlp]:", {x: ("K48b2", pj(pd + "/metrics.json", x), "K48v5", pj(K_PROBE, x)) for x in ("val", "test")})
        print("D7 the four 021 checks (descriptive; 021 stays closed):", {
            "head <= 80": all(head(n, x) <= 80 for x in ("val", "test")),
            "MSE <= L2 mean x 1.05": all(mse(n, x) <= 1.05 * L2_MSE[x] for x in ("val", "test")),
            "valid >= 0.56": None if N_PCT is None else N_PCT >= 56,
            "round-trip margin >= 13": mg(rt["sets"]["vae_prior"]["round_trip"]) >= 13 if rt else None})
    if "INCOMPLETE" in (S, P, Q):
        row = "5: INCOMPLETE | kept: undecided | relaunch the queue"
    elif S.startswith("VALID_UP") and (P.startswith("POSE_LOST") or Q.startswith("SHARP_LOST")):
        row = "3: validity bought at too high a price | kept: K48v5"
    elif S == "VALID_UP":
        row = "1: beta 0.2 buys validity back | kept: K48b2"
    elif S == "VALID_UP MARGINAL":
        row = "2: a gain that a low K48v5 could explain | kept: K48b2, provisional"
    else:
        row = "4: beta 0.2 does not clearly buy it back | kept: K48v5"
    print("decision row", row, "| S", S, "| P", P, "| Q", Q, "|", "; ".join(label) or "no label")
    EOF

Also confirm: `training.steps` 48,000, `train_poses` 25,600, `train_samples` 204,800, `train_fit.samples`
204,800, `split sha ok` True, `stopped_early` absent, 15 history rows, "lr equal" True; every session of
every run git dirty false; no `train_images.u8` left; `area_bounds_px` [2642, 4662] and `train_images` 51,200
in every sample run; "val reconstructions equal" True for both models; H0 machines without an H0 run: 0;
the round trip's refit `matches` true; `git diff --quiet 5020624 HEAD -- src/strike_a_pose/train uv.lock
pyproject.toml` exits 0. If "lr equal" is False, compare the numbers before concluding anything. Look at
`samples.png` (K48b2 seed 0 beside K48v5's) and `recon_val.png`, and say in the README what they show.

README in the style of `docs/results/033-kept-model-v5/README.md`, in this order:

1. The verdict lines S, P, Q, then the reading R, then C0 and H0 (once per machine). Any MARGINAL suffix or label
   stands in the same line as its verdict. Then the kept model that the row names, as a proposal.
2. What ran.
3. Main table with columns V1, K48v5, K48b2: dataset, train poses, beta, steps, fresh valid share of 4,096
   (V1: "not possible, checkpoint gone"), seed-0 valid of 1,024, test and val head, train fit, gap, test MSE, its
   ratio to K48v5 and to V1, final KL, round-trip margin.
4. The guard against a low K48v5, in two or three sentences: what the fresh draws showed, and what one
   training seed still leaves open. Never write that beta "caused" a MARGINAL gain.
5. D1 to D8. Put the count per sampling seed in a table.
6. The decision row, copied from the spec; what the outcome says.
7. Checks; run log with a table "step, machine, boot" from `beta034_steps.tsv`; every `STALE`, `resume` and
   `QUEUE_INCOMPLETE` line; tasks used.
8. Limits; expectation vs outcome; **ELI5**.

023 may be mentioned for direction only: never put a 10-epoch number in a column beside a 48,000-step one.
Ledger: a K48b2 row under K48v5 in the "60-epoch models" table, named "15 epochs on v5 (48,000 steps)"; its
"Prior valid" cell holds the seed-0 share, like the rest of the column, with the fresh share beside it and
labelled; K48v5's row gets its fresh share in the same way; a paragraph after 033's, a regularity bullet, a
timings line.
