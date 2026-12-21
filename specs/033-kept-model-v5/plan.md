# Implementation Plan: Does the variety gain carry to the kept model?

Spec: [spec.md](spec.md). Branch `033-kept-model-v5` (scope at `d1195d8`). Five configs, one queue, one
test file, then the campaign and results. No change under `src/`.

## Files

| File | New | Content |
|---|---|---|
| `configs/smpl_proc_v5/ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml` | yes | arm K48v5 |
| `configs/smpl_proc_v3/sample_k48v5.yaml` | yes | K48v5's prior samples on V1's yardstick |
| `configs/smpl_proc_v3/sample_repro033.yaml` | yes | rule H0 |
| `configs/smpl_proc_v3/probe_k48v5.yaml` | yes | latent probe for the round trip |
| `configs/smpl_proc_v3/roundtrip_k48v5.yaml` | yes | round trip |
| `docs/campaign-scripts/kept033_queue.sh` | yes | queue (full text below) |
| `tests/test_kept033_files.py` | yes | variational disk-loader test, config and queue file tests |
| `docs/results/033-kept-model-v5/` | yes, block C | records and README after the run |

Nothing else changes in block B. If block B finds that a change under `src/` is needed, stop and hand
back to the lead.

## Configs (full text)

`configs/smpl_proc_v5/ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml` (V1's file with the header, `run_name`,
`dataset_dir`, `split_file`, `epochs` and `early_stop` lines replaced and four lines appended; every
other line byte-identical):

    # spec 033 arm K48v5: the kept model's recipe, 021 V1 (ae_l128_vae_beta0.1_pose_l0.03.yaml), on smpl_proc_v5:
    # 25,600 train poses (4x V1's 6,400), 15 epochs = 48,000 optimizer steps as V1, cosine LR to 0 over them; seed 0.
    run_name: ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5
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
    beta: 0.1                              # spec 021: R2b-v3 value (prior valid 0.590)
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

`configs/smpl_proc_v3/sample_k48v5.yaml`:

    # spec 033: N(0, I) prior samples of K48v5 (n 1024, sampling seed 0: V1's z), scored against smpl_proc_v3's
    # train split on purpose: the same area band [2642, 4662] px and the same 51,200 neighbour images as V1's 41.6 %.
    # (Never point this at smpl_proc_v5: `sample` holds the whole train split in memory.) No reference_checkpoint.
    # Run: strike-a-pose-eval sample --config configs/smpl_proc_v3/sample_k48v5.yaml --checkpoint <K48v5 run>/best.pt
    run_name: sample-k48v5-on-v3
    run_root: runs                         # git-ignored
    seed: 0
    dataset_dir: data/generated/smpl_proc_v3
    split_file: splits/smpl_proc_v3.json
    checkpoint: runs/ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5-YYYYmmddTHHMMSSZ/best.pt   # placeholder: --checkpoint
    n_samples: 1024
    n_recon: 1024
    batch_size: 256
    iou_threshold: 0.075                   # 003 default (half the render ambient floor)
    figure_samples: 32

`configs/smpl_proc_v3/sample_repro033.yaml`:

    # spec 033 rule H0: the recorded 10-epoch control's prior samples (022 V1-short, 211/1024) drawn again in this
    # environment, with its own settings (sample_l128_vae_beta0.1_pose_l0.03_e10.yaml); a harness check, not a result.
    # Run: strike-a-pose-eval sample --config configs/smpl_proc_v3/sample_repro033.yaml --checkpoint <V1-short run>/best.pt
    run_name: sample-v1short-repro033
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

`configs/smpl_proc_v3/probe_k48v5.yaml` (`probe.yaml` with another `run_name` and placeholder):

    # spec 033: latent probe of K48v5 on smpl_proc_v3 (probe.yaml with another run_name): fitted and scored on the
    # same images as V1's probe (68.0 / 66.1 mm); needed by the round trip.
    # Run: strike-a-pose-eval probe --config configs/smpl_proc_v3/probe_k48v5.yaml --checkpoint <K48v5 run>/best.pt
    run_name: probe-k48v5-on-v3
    run_root: runs                          # git-ignored
    seed: 0
    dataset_dir: data/generated/smpl_proc_v3
    split_file: splits/smpl_proc_v3.json
    checkpoint: runs/ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5-YYYYmmddTHHMMSSZ/best.pt   # placeholder: --checkpoint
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

`configs/smpl_proc_v3/roundtrip_k48v5.yaml`:

    # spec 033: probe round trip (spec 016) of K48v5's sample run, shuffled-pose control on; V1's settings.
    # Run: strike-a-pose-eval round-trip --config configs/smpl_proc_v3/roundtrip_k48v5.yaml --sample-run SAMPLE --probe-run PROBE
    run_name: roundtrip-k48v5-on-v3
    run_root: runs                         # git-ignored
    seed: 0
    sample_run: runs/sample-k48v5-on-v3-YYYYmmddTHHMMSSZ   # placeholder: --sample-run
    probe_run: runs/probe-k48v5-on-v3-YYYYmmddTHHMMSSZ     # placeholder: --probe-run
    smpl_model_path: assets/smpl/SMPL_NEUTRAL.npz
    calibration_percentile: 5.0
    control: true
    figure_samples: 8

Glob safety: no run name used by the queue, followed by `-2026`, is a prefix of another run name.

## Queue (`docs/campaign-scripts/kept033_queue.sh`; full text, POSIX `sh`)

Modelled on `poses032_queue.sh` (guards, `gen`, `train`) and `loader031_queue.sh` (one-epoch check).
Remove the 4-space Markdown indent; heredoc bodies and `EOF` then start at column 0.

    #!/bin/sh
    # Spec 033 kept model on v5 (specs/033-kept-model-v5/). Checks first: C0 (the pixels of smpl_proc_v3 and
    # smpl_proc_v5 are the recorded ones), H0 (the sampler reproduces the recorded 10-epoch control, 211/1024) and
    # B0 (V1's recipe, with train_images: disk, for epoch 1 only, against row 1 of V1's recorded history). Then
    # arm K48v5: V1's recipe (128-d VAE, beta 0.1, pose head 0.03 on mu, seed 0) on smpl_proc_v5 (25600 train
    # poses, disk loader), 15 epochs = 48000 steps = V1's step budget; then its prior samples, probe and round
    # trip, all on smpl_proc_v3 (V1's reference images; smpl_proc_v5's train split is never loaded by an eval step).
    # About 6.5 h: four (at most six) tracked tasks.
    # Run as ONE tracked background task (timeout 2 h); keep the session active; run nothing else meanwhile.
    # Copy to data/kept033_queue.sh; run: sh data/kept033_queue.sh >> data/kept033_queue.log 2>&1
    # Idempotent: finished steps are skipped; a generation killed part-way (manifest not complete) is redone with
    # --overwrite; unfinished training resumes from checkpoint.pt (saved every epoch; the train images are repacked
    # each session); a training dir killed before its first checkpoint, or an evaluation dir without its result
    # file, is moved to runs/stale033/ and restarted fresh (not counted as OOM). The probe cannot resume: it starts
    # only in the first PROBE_LATEST_S seconds of a task.
    # Terminal lines: the final "DONE" line with the QUEUE prefix (last line), QUEUE_INCOMPLETE, MEMORY_STOP.
    cd /home/user/strike-a-pose
    mkdir -p data
    exec 9> data/smpl_queue.lock
    flock -n 9 || { echo "[$(date -u +%H:%M:%S)] another queue holds the lock; exiting"; exit 0; }
    T0=$(date +%s)
    U="uv run --locked"
    MEM_NEED_MB=9728     # spec 033 Q6: as 030 to 032 (P48v5 peak 6192.0 MB, V1 6222.8 MB, sample 5538.3 MB)
    DISK_NEED_MB=17408   # spec 033 Q6: the 9600 MiB train-image pack + a regenerated smpl_proc_v5 (4.7 GB) + headroom
    PROBE_LATEST_S=3900  # spec 033 Q7: slowest recorded v3 probe 2791 s + round trip 378 s inside the 7200 s task
    LAUNCH="$(cat /proc/sys/kernel/random/boot_id)-$$"  # resume guard per queue launch (as spec 030 decision 5)
    c3=configs/smpl_proc_v3
    c5=configs/smpl_proc_v5
    V3=data/generated/smpl_proc_v3
    V5=data/generated/smpl_proc_v5
    SP3=splits/smpl_proc_v3.json
    SP5=splits/smpl_proc_v5.json
    PIX3=df56a6425851fae85ce593d54fd053521dcf746d884fcd30037d6eabd8e2d59e   # V1's dataset.checksums_sha256 (the pixels)
    PIX5=79b3433aa32f28cd4e1d2d91631bae69499b435f74d9448a049040f7b3851eb0   # P48v5's dataset.checksums_sha256
    K=ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5
    B=ae-l128-vae-beta0.1-pose-l0.03-v1disk1-smpl_proc_v3
    S=ae-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3
    SK=sample-k48v5-on-v3
    SR=sample-v1short-repro033
    PK=probe-k48v5-on-v3
    RK=roundtrip-k48v5-on-v3
    V1_REC=docs/results/021-generative-pose-vae/ae-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T023050Z
    S_REC=docs/results/022-head-on-z/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z
    TRAIN_BASE=5020624   # spec 033 FR-003: training code of the 031 disk loader (guard base since 031)
    latest() { ls -d runs/$1-2026* 2>/dev/null | sort | tail -1; }
    log() { echo "[$(date -u +%H:%M:%S)] $*"; }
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
      mkdir -p runs/stale033 && mv "$1" runs/stale033/ && log "STALE $1 had no $2; moved to runs/stale033/; starting fresh (not counted as OOM)"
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
    c0() {  # spec 033 rule C0; $1 dataset dir, $2 committed split, $3 recorded checksums.json SHA-256, $4 train poses
      $U python -c "import json,sys;from strike_a_pose.data import manifest_content_sha256 as h;from strike_a_pose.datagen.io import load_manifest as m;s=json.load(open('$2'));sys.exit(0 if h(m('$1'))==s['manifest_content_sha256'] and s['counts']['train']['poses']==$4 else 1)" >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: C0: $2 does not pin the generated $1 (or has not $4 train poses)"; exit 1; }
      [ "$(sha256sum $1/checksums.json | cut -d' ' -f1)" = "$3" ] || { log "QUEUE_INCOMPLETE: C0 PIXELS_DIFFER ($1/checksums.json is not the recorded $3); the lead rules"; exit 1; }
    }
    h0() {  # spec 033 rule H0: V1-short's recorded prior samples, counts and area band exact, before any training
      t=$(latest $S)
      if [ -z "$t" ] || [ ! -f "$t/best.pt" ]; then log "H0 not checked: no V1-short best.pt in runs/"; return 0; fi
      e=$(latest $SR)
      if [ -n "$e" ] && [ ! -f "$e/samples.json" ]; then stale "$e" samples.json; e=""; fi
      if [ -z "$e" ]; then
        memcheck "$SR"
        log "start $SR"; $U strike-a-pose-eval sample --config $c3/sample_repro033.yaml --checkpoint "$t/best.pt"; rc=$?
        [ "$rc" = 137 ] && memstop "$SR killed (exit 137)"
        e=$(latest $SR)
      fi
      if [ -n "$e" ] && $U python - "$e/samples.json" "$S_REC/samples.json" >/dev/null 2>&1 <<'EOF'
    import json
    import sys
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    keys = ("n", "fail_empty", "fail_area", "fail_components")
    same = all(a["sets"][s][k] == b["sets"][s][k] for s in ("vae_prior", "vae_recon_val") for k in keys)
    ok = same and a["criteria"] == b["criteria"] and a["checkpoint"]["sha256"] == b["checkpoint"]["sha256"]
    sys.exit(0 if ok else 1)
    EOF
      then log "H0 REPRODUCED ($e)"; return 0; fi
      if [ -f data/repro033.override ]; then log "H0 NOT_REPRODUCED; lead ruling in data/repro033.override: going on (provisional)"; return 0; fi
      log "QUEUE_INCOMPLETE: H0 NOT_REPRODUCED (${e:-no run} against $S_REC); the lead rules before any training"
      exit 1
    }
    b0() {  # spec 033 rule B0: epoch 1 of V1's config with train_images disk (48000-step cosine kept), row 1 against V1's
      d=$(latest $B)
      if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then stale "$d" checkpoint.pt; d=""; fi
      if [ -z "$d" ]; then
        memcheck "$B"
        log "start $B (epoch 1 only, rule B0)"
        $U python - $c3/ae_l128_vae_beta0.1_pose_l0.03.yaml $B <<'EOF'
    import sys
    from strike_a_pose.train.config import load_config
    from strike_a_pose.train.trainer import run_training
    cfg = load_config(sys.argv[1]).with_overrides(run_name=sys.argv[2], train_images="disk")
    log = lambda m: print(m, flush=True)
    run_training(cfg, argv=["kept033_queue", *sys.argv[1:]], log=log, stop_after_epoch=1)
    EOF
        rc=$?
        [ "$rc" = 137 ] && memstop "$B killed (exit 137)"
        [ "$rc" != 0 ] && { log "QUEUE_INCOMPLETE: $B exit $rc"; exit 1; }
        d=$(latest $B)
      fi
      rm -f "${d:?}/train_images.u8"  # a run stopped after an epoch leaves its pack (2400 MiB)
      r=$($U python - "$d/history.csv" "$V1_REC/history.csv" 2>/dev/null <<'EOF'
    import csv
    import sys
    a, b = (next(csv.DictReader(open(p))) for p in sys.argv[1:3])
    keys = ("train_loss", "val_loss", "train_recon", "train_kl", "train_pose")
    rel = max(abs(float(a[k]) / float(b[k]) - 1) for k in keys)
    exact = all(a[k] == b[k] for k in (*keys, "lr", "train_grad"))
    print("EXACT" if exact else "NEAR" if a["lr"] == b["lr"] and rel <= 0.03 else "DIFFERS", f"max_rel={rel:.2e}")
    EOF
    )
      case "$r" in
        EXACT*|NEAR*) log "B0 $r ($d)"; return 0;;
      esac
      if [ -f data/base033.override ]; then log "B0 ${r:-DIFFERS}; lead ruling in data/base033.override: going on (provisional)"; return 0; fi
      log "QUEUE_INCOMPLETE: B0 ${r:-DIFFERS (no row)} (row 1 of $d against V1's); the lead rules before any training"
      exit 1
    }
    train() {  # $1 config, $2 run_name prefix
      d=$(latest "$2")
      if [ -n "$d" ] && [ -f "$d/aborted.json" ]; then log "ABORTED $d (see aborted.json); skipping"; return 0; fi
      if [ -n "$d" ] && [ -f "$d/metrics.json" ]; then return 0; fi
      if [ -n "$d" ] && [ ! -f "$d/checkpoint.pt" ]; then stale "$d" checkpoint.pt; d=""; fi
      memcheck "$2"
      if [ -z "$d" ]; then log "start $2"; $U strike-a-pose-train --config "$1"; rc=$?
      else
        # OOM guard: a second failed resume of the same run in the same queue launch -> terminal stop (per launch, as spec 030).
        if [ -f "$d/resume_tried" ] && [ "$(cat "$d/resume_tried")" = "$LAUNCH" ]; then memstop "$d unfinished after a resume (likely OOM)"; fi
        echo "$LAUNCH" > "$d/resume_tried"; log "resume $d"; $U strike-a-pose-train --resume "$d"; rc=$?
      fi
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
    evaluate() {  # spec 033 Q4, Q5: sample, probe and round trip of K48v5's scored weights, all on smpl_proc_v3
      k=$(latest $K)
      if [ -z "$k" ] || [ ! -f "$k/metrics.json" ]; then log "skip evaluation: no finished $K"; return 0; fi
      ck=$(selected "$k")
      [ -n "$ck" ] || { log "QUEUE_INCOMPLETE: scored weights of $k missing"; exit 1; }
      if ! finished $SK samples.json; then
        memcheck "$SK"
        log "start $SK on $ck"; $U strike-a-pose-eval sample --config $c3/sample_k48v5.yaml --checkpoint "$ck"; rc=$?
        [ "$rc" = 137 ] && memstop "$SK killed (exit 137)"
        [ "$rc" != 0 ] && { log "sample exit $rc"; return 0; }
      fi
      if ! finished $PK metrics.json; then
        used=$(($(date +%s) - T0))
        [ "$used" -gt "$PROBE_LATEST_S" ] && { log "QUEUE_INCOMPLETE: $used s used, too late to start the probe in this task; start the next task (expected, not a failure)"; exit 1; }
        memcheck "$PK"
        log "start $PK on $ck"; $U strike-a-pose-eval probe --config $c3/probe_k48v5.yaml --checkpoint "$ck"; rc=$?
        [ "$rc" = 137 ] && memstop "$PK killed (exit 137)"
        [ "$rc" != 0 ] && { log "probe exit $rc"; return 0; }
      fi
      if ! finished $RK samples.json; then
        memcheck "$RK"
        log "start $RK"; $U strike-a-pose-eval round-trip --config $c3/roundtrip_k48v5.yaml --sample-run "$(latest $SK)" --probe-run "$(latest $PK)"; rc=$?
        [ "$rc" = 137 ] && memstop "$RK killed (exit 137)"
        [ "$rc" != 0 ] && log "round-trip exit $rc"
      fi
      return 0
    }
    # preflight (spec 033 FR-002): every check before any compute
    memcheck "the preflight"
    for n in train eval data; do
      ps -eo cmd | grep -q "[s]trike-a-pose-$n" && { log "QUEUE_INCOMPLETE: a strike-a-pose-$n process is already running (one owner per heavy job)"; exit 1; }
    done
    free_mb=$(df -Pm . | awk 'NR==2{print $4}')
    [ "${free_mb:-0}" -ge "$DISK_NEED_MB" ] || { log "QUEUE_INCOMPLETE: ${free_mb:-?} MB disk free < $DISK_NEED_MB MB"; exit 1; }
    git ls-files --error-unmatch $SP3 $SP5 >/dev/null 2>&1 || { log "QUEUE_INCOMPLETE: $SP3 or $SP5 is not committed"; exit 1; }
    grep -q ANCHOR_OK data/headz022_anchor.ok 2>/dev/null || { log "QUEUE_INCOMPLETE: environment anchor not passed (runbook step 5)"; exit 1; }
    $U python - >/dev/null 2>&1 <<'EOF' || { log "QUEUE_INCOMPLETE: slice 033 configs missing or wrong (block B first)"; exit 1; }
    import dataclasses
    import math
    import sys
    from strike_a_pose.eval import probe_config, roundtrip_config, sample_config
    from strike_a_pose.train.config import load_config
    c3 = "configs/smpl_proc_v3/"
    v1 = load_config(c3 + "ae_l128_vae_beta0.1_pose_l0.03.yaml")
    k = load_config("configs/smpl_proc_v5/ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml")
    ok = k == dataclasses.replace(
        v1, run_name="ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5", dataset_dir="data/generated/smpl_proc_v5",
        split_file="splits/smpl_proc_v5.json", epochs=15, early_stop=None, score_train_pose=True, train_images="disk")
    ok = ok and (k.variational, k.beta, k.pose_weight, k.pose_input, k.latent_dim) == (True, 0.1, 0.03, "mu", 128)
    ok = ok and (k.seed, k.select_weights, k.lr_schedule, k.context_pca_k) == (0, "best_val", "cosine", None)
    ok = ok and k.epochs * math.ceil(25600 * 8 / 64) == 48000 == v1.epochs * math.ceil(6400 * 8 / 64)
    s = sample_config.load_config(c3 + "sample_l128_vae_beta0.1_pose_l0.03_e10.yaml")
    drop = dict(run_name="x", checkpoint="x")
    for f in ("sample_k48v5.yaml", "sample_repro033.yaml"):
        ok = ok and dataclasses.replace(sample_config.load_config(c3 + f), **drop) == dataclasses.replace(s, **drop)
    p, q = (probe_config.load_config(c3 + f) for f in ("probe.yaml", "probe_k48v5.yaml"))
    ok = ok and dataclasses.replace(p, **drop) == dataclasses.replace(q, **drop)
    r, t = (roundtrip_config.load_config(c3 + f) for f in ("roundtrip_l128_vae_beta0.1_pose_l0.03.yaml", "roundtrip_k48v5.yaml"))
    drop = dict(run_name="x", sample_run="x", probe_run="x")
    ok = ok and dataclasses.replace(r, **drop) == dataclasses.replace(t, **drop)
    sys.exit(0 if ok else 1)
    EOF
    git diff --quiet HEAD -- src/ uv.lock pyproject.toml configs/ splits/ || { log "QUEUE_INCOMPLETE: src/, configs/, splits/ or lock files dirty (commit or stash first)"; exit 1; }
    # spec 033 FR-003: training code and dependencies identical to the 031 disk loader (guard base 5020624)
    git diff --quiet $TRAIN_BASE HEAD -- src/strike_a_pose/train uv.lock pyproject.toml || { log "QUEUE_INCOMPLETE: training code or dependencies changed since $TRAIN_BASE (spec 033 FR-003)"; exit 1; }
    [ -f "$V1_REC/history.csv" ] && [ -f "$S_REC/samples.json" ] || { log "QUEUE_INCOMPLETE: reference record $V1_REC or $S_REC missing"; exit 1; }
    [ -f assets/smpl/SMPL_NEUTRAL.npz ] || { log "QUEUE_INCOMPLETE: SMPL model file missing"; exit 1; }
    has() { e=$(latest $1); [ -n "$e" ] && [ -f "$e/$2" ]; }
    pending() {
      d=$(latest $K); [ -n "$d" ] && [ -f "$d/aborted.json" ] && return 1
      has $K metrics.json && has $SK samples.json && has $PK metrics.json && has $RK samples.json && return 1
      return 0
    }
    pass=0
    while [ $pass -lt 2 ]; do
    pass=$((pass+1)); log "pass $pass"
    gen $c3/generate.yaml $V3
    c0 $V3 $SP3 $PIX3 6400
    h0
    b0
    gen $c5/generate.yaml $V5
    c0 $V5 $SP5 $PIX5 25600
    train $c5/ae_l128_vae_beta0.1_pose_l0.03_k48v5.yaml $K
    evaluate
    pending || break
    done
    pending && { log "QUEUE_INCOMPLETE after $pass passes (see exit lines)"; exit 1; }
    log "QUEUE_DONE"

Designer's checks of this text (2026-12-21): `sh -n` passes; the preflight's config block returns true on
the configs above; B0's comparison reads EXACT for V1 against itself and DIFFERS for V1-short against
V1 (another learning-rate horizon); H0's comparison passes for the recorded V1-short sample run and
fails for another model's. The queue itself was not run.

## Time and memory

Measured inputs: P48v5 mean epoch 1,162.8 s (1,087.8 to 1,271.3), pack 274 to 350 s per session, train
fit and scoring about 230 s; v3 load 80 to 216 s, v3 epoch 290 to 330 s; `sample` on v3 103 to 188 s;
`probe` on v3 2,024 to 2,791 s; `round-trip` on v3 332 to 378 s.

| Step | Estimate |
|---|---|
| Preflight, C0, four launches | about 5 min |
| H0 | about 3 min |
| B0 (load, one epoch) | about 8 min |
| K48v5 pack, 3 to 4 sessions | 16 to 22 min |
| K48v5 15 epochs | about 291 min (272 to 318) |
| Partial epochs lost at task caps | 10 to 40 min |
| Train fit and scoring | about 4 min |
| Prior samples | about 3 min |
| Probe and round trip | 40 to 53 min |
| Total | about 6.3 to 7.6 h |

At the mean rate: task 1 runs the checks and epochs 1 to 5; task 2 epochs 6 to 10; task 3 epochs 11 to
15, scoring and probably the samples; task 4 the rest. The log line "too late to start the probe in
this task" at the end of task 3 is the expected path. **Four tasks expected, at most six** (five at the
slow epoch rate; one more if v5 must be regenerated, about 50 min). A fresh container first needs
runbook steps 2 to 5 in a task of its own (not counted).

Memory: K48v5 about 6.2 to 6.6 GB (P48v5 6,192.0 MB on the same data; V1 6,222.8 MB); B0 below that;
`sample` 5.5 GB, `probe` 1.5 GB, `round-trip` 2.8 GB (V1's own peaks on v3). Guard 9,728 MB. Disk: the
9,600 MiB pack in K48v5's run dir during each session; B0's 2,400 MiB pack is deleted by the queue.

## Run (block C; one owner)

`cp docs/campaign-scripts/kept033_queue.sh data/`, then ONE tracked background command
(`run_in_background: true`, `timeout: 7200000`):

    cd /home/user/strike-a-pose && sh data/kept033_queue.sh >> data/kept033_queue.log 2>&1

Before each launch: `free -m` (available >= 9,728 MB), `df -h .` (>= 17 GB), `flock -n
data/smpl_queue.lock true` exits 0, `git status --short` empty, no `strike-a-pose-*` process and no queue
shell. Run nothing else meanwhile, tests included. When a task ends without `QUEUE_DONE`, launch the same
command again at once, except on these lines, which go to the lead with the file they name: `C0`, `H0
NOT_REPRODUCED`, `B0 DIFFERS`, `MEMORY_STOP`, `MemAvailable`, or a sixth task without `QUEUE_DONE`. Only the
lead writes `data/repro033.override` or `data/base033.override`.

## Results

Copy into `docs/results/033-kept-model-v5/` (never `.pt`, never `train_images.u8`): K48v5 `config.yaml
history.csv metrics.json recon_val.png run_info.json`; the one-epoch run (`...-v1disk1-...`) `config.yaml
history.csv run_info.json`; `sample-v1short-repro033` and `sample-k48v5-on-v3` `config.yaml run_info.json
samples.json samples.png`; `probe-k48v5-on-v3` `config.yaml metrics.json run_info.json` and its two
figures; `roundtrip-k48v5-on-v3` `config.yaml run_info.json samples.json round_trip.png
round_trip_iou.png round_trip_per_image.json`. Then, with nothing else running (tried by the designer
on copies of V1's records standing in for K48v5):

    uv run --locked python - <<'EOF'
    import csv, glob, hashlib, json, re
    R33 = "docs/results/033-kept-model-v5"
    R21 = "docs/results/021-generative-pose-vae"
    V1_REC = R21 + "/ae-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T023050Z"
    V1_RT = R21 + "/roundtrip-l128-vae-beta0.1-pose-l0.03-smpl_proc_v3-20261103T151454Z/samples.json"
    V1_PROBE = R21 + "/probe-smpl_proc_v3-20261103T090644Z/metrics.json"
    S_REC = "docs/results/022-head-on-z/sample-l128-vae-beta0.1-pose-l0.03-e10-smpl_proc_v3-20261202T232503Z/samples.json"
    P_REC = "docs/results/032-poses-v5/ae-l128-direct-p48v5-smpl_proc_v5-20261221T152128Z"
    M, U = 4.2, 2.09
    V_BAR, V_NOISE = 82, 40
    L2_MSE = {"test": (0.0016472 + 0.00165959) / 2, "val": (0.00166906 + 0.00168247) / 2}
    one = lambda p: (sorted(glob.glob(p)) or [None])[-1]
    js = lambda p: json.load(open(p))
    hist = lambda d: list(csv.DictReader(open(d + "/history.csv")))
    def marg(x, bar, noise):  # past the bar (x >= bar > 0) by less than one noise unit
        return " MARGINAL" if x < bar + noise else ""
    v1, p48 = js(V1_REC + "/metrics.json"), js(P_REC + "/metrics.json")
    head = lambda m, s: m["splits"][s]["pose_head"]["mpjpe_mm"]
    mse = lambda m, s: m["splits"][s]["image"]["ae"]["image_mse"]
    assert (head(v1, "test"), head(v1, "val"), mse(v1, "test")) == (64.8024, 66.7913, 0.00169166)
    assert (head(p48, "test"), p48["train_fit"]["pose_head"]["mpjpe_mm"]) == (48.787, 42.3713)
    rt1 = js(V1_RT)
    n_valid = lambda s: s["n"] - s["fail_empty"] - s["fail_area"] - s["fail_components"]
    c1 = n_valid(rt1["sets"]["vae_prior"])
    assert c1 == 426 and rt1["criteria"]["area_bounds_px"] == [2642.0, 4662.0]
    label = []
    d = one(f"{R33}/sample-v1short-repro033-2026*")
    if d is None:
        print("H0 not checked")
    else:
        a, b = js(d + "/samples.json"), js(S_REC)
        keys = ("n", "fail_empty", "fail_area", "fail_components")
        ok = a["criteria"] == b["criteria"] and all(a["sets"][s][k] == b["sets"][s][k] for s in b["sets"] for k in keys)
        print("H0", "REPRODUCED" if ok else "NOT_REPRODUCED", "every float equal too:", a["sets"] == b["sets"], n_valid(a["sets"]["vae_prior"]))
        if not ok:
            label.append("provisional (sampler not reproduced)")
    d = one(f"{R33}/ae-l128-vae-beta0.1-pose-l0.03-v1disk1-smpl_proc_v3-2026*")
    if d is None:
        print("B0 missing")
        label.append("provisional (V1 baseline not checked)")
    else:
        a, b = hist(d)[0], hist(V1_REC)[0]
        keys = ("train_loss", "val_loss", "train_recon", "train_kl", "train_pose")
        rel = {k: float(a[k]) / float(b[k]) - 1 for k in keys}
        exact = all(a[k] == b[k] for k in (*keys, "lr", "train_grad"))
        B0 = "EXACT" if exact else "NEAR" if a["lr"] == b["lr"] and max(map(abs, rel.values())) <= 0.03 else "DIFFERS"
        print("B0", B0, rel)
        if B0 != "EXACT":
            label.append("V1 not bit-reproducible here" if B0 == "NEAR" else "provisional (V1's first epoch differs)")
    label = "; ".join(label)
    kd = one(f"{R33}/ae-l128-vae-beta0.1-pose-l0.03-k48v5-smpl_proc_v5-2026*")
    V = S = Q = "INCOMPLETE"
    if kd is not None and glob.glob(kd + "/metrics.json"):
        k, hk, h1, hp = js(kd + "/metrics.json"), hist(kd), hist(V1_REC), hist(P_REC)
        t = k["training"]
        print("K48v5", kd, "steps", t["steps"], "poses", t["train_poses"], "selection", k["selection"], "\n  split sha ok",
              k["dataset"]["split_file_sha256"] == hashlib.sha256(open("splits/smpl_proc_v5.json", "rb").read()).hexdigest())
        dv = head(k, "test") - head(v1, "test")
        V = ("GAIN_CARRIES" + marg(-dv, M, U) if dv <= -M else "GAIN_DOES_NOT" if dv >= -U else "UNCLEAR")
        print("V", V, label, "| dV", dv, "test", head(k, "test"), "V1", head(v1, "test"), "| val", head(k, "val"), "dval", head(k, "val") - head(v1, "val"))
        dp = head(k, "test") - head(p48, "test")
        P = ("COSTS" + marg(dp, M, U) if dp >= M else "BETTER" + marg(-dp, M, U) if dp <= -M else "NO_MEASURABLE_COST" if abs(dp) <= U else "UNCLEAR")
        print("P (reading, no rule)", P, "| dP", dp, "vs P48v5 test", head(p48, "test"), "| val", head(k, "val") - head(p48, "val"))
        q = mse(k, "test") / mse(v1, "test")
        Q = "RAIL_BROKEN" + (" MARGINAL" if q <= 1.10 else "") if q > 1.05 else "RAIL_HELD"
        print("Q", Q, "| test MSE", mse(k, "test"), "ratio to V1", q, "| val", mse(k, "val"), mse(k, "val") / mse(v1, "val"))
        fit, fit_p = k["train_fit"]["pose_head"]["mpjpe_mm"], p48["train_fit"]["pose_head"]["mpjpe_mm"]
        print("D1 train fit", fit, "gap", head(k, "test") - fit, "| P48v5", fit_p, head(p48, "test") - fit_p, "| V1: no recorded train fit")
        at = lambda h, i, c: float(h[i][c])
        print("D2 equal steps (K epoch k, V1 epoch 4k), train_pose / train_recon / train_kl / val_loss:")
        for i in range(len(hk)):
            print("  ", i + 1, [(at(hk, i, c), at(h1, 4 * i + 3, c)) for c in ("train_pose", "train_recon", "train_kl", "val_loss")])
        print("   lr equal:", all(abs(at(hk, i, "lr") - at(h1, 4 * i + 3, "lr")) <= 1e-9 for i in range(len(hk))),
              "| final train_pose P48v5", at(hp, -1, "train_pose"))
        kl = at(hk, -1, "train_kl")
        info = js(kd + "/run_info.json")
        es = [at(hk, i, "epoch_s") for i in range(len(hk))]
        loads = re.findall(r"loaded train 204800 / val 6400 images \((\d+) s\)", open("data/kept033_queue.log").read())
        print("D6 peak RSS", info["peak_rss_mb"], "mean epoch_s", sum(es) / len(es), min(es), max(es), "loads", loads,
              "sessions", [s["start_epoch"] for s in info["sessions"]], "train wall", info["train_wall_s"], "run wall", info["wall_s"])
        sd = one(f"{R33}/sample-k48v5-on-v3-2026*")
        if sd is not None:
            s = js(sd + "/samples.json")
            assert s["criteria"] == rt1["criteria"], "area band or neighbour set differs from V1's"
            assert s["checkpoint"]["sha256"] and s["dataset"]["name"] == "smpl_proc_v3"
            c = n_valid(s["sets"]["vae_prior"])
            dc = c - c1
            S = ("VALID_UP" + marg(dc, V_BAR, V_NOISE) if dc >= V_BAR else "VALID_DOWN" + marg(-dc, V_BAR, V_NOISE) if dc <= -V_BAR
                 else "VALID_SAME" if abs(dc) <= V_NOISE else "UNCLEAR")
            print("S", S, label, "| valid", c, "/ 1024 =", c / 1024, "V1", c1, c1 / 1024, "diff", dc)
            for n in ("vae_prior", "vae_recon_val"):
                print("D3", n, "K", s["sets"][n], "\n     V1", {x: y for x, y in rt1["sets"][n].items() if x != "round_trip"})
            print("D4 final train KL", kl, "V1", at(h1, -1, "train_kl"), "| valid predicted from KL (ledger slope -0.29 pts / nat):",
                  41.6 - 0.29 * (kl - at(h1, -1, "train_kl")), "measured", 100 * c / 1024)
            rd = one(f"{R33}/roundtrip-k48v5-on-v3-2026*")
            rt = js(rd + "/samples.json") if rd else None
            mg = lambda x: 100 * (x["plausible_fraction"] - x["control_plausible_fraction"])
            if rt:
                for n in ("vae_prior", "vae_recon_val", "real_test"):
                    a, b = rt["sets"][n]["round_trip"], rt1["sets"][n]["round_trip"]
                    print("D5 round trip", n, "plausible / control / margin pts:", a["plausible_fraction"], a["control_plausible_fraction"], mg(a),
                          "| V1", b["plausible_fraction"], b["control_plausible_fraction"], mg(b))
                print("   tau", rt["round_trip_criteria"]["calibration"]["tau"], "V1", rt1["round_trip_criteria"]["calibration"]["tau"],
                      "refit matches", rt["round_trip_criteria"]["probe"]["refit"]["matches"])
            pd = one(f"{R33}/probe-k48v5-on-v3-2026*")
            if pd:
                pj = lambda m, x: {kk: m["splits"][x]["targets"]["joints_world"][kk]["mpjpe_mm"] for kk in ("ridge", "mlp")}
                a, b = js(pd + "/metrics.json"), js(V1_PROBE)
                print("D5 probe joints_world", {x: (pj(a, x), pj(b, x)) for x in ("val", "test")}, "(K, V1)")
            print("D7 the four 021 checks (descriptive; 021 stays closed):", {
                "head <= 80": all(head(k, x) <= 80 for x in ("val", "test")),
                "MSE <= L2 mean x 1.05": all(mse(k, x) <= 1.05 * L2_MSE[x] for x in ("val", "test")),
                "valid >= 0.56": c / 1024 >= 0.56,
                "round-trip margin >= 13": mg(rt["sets"]["vae_prior"]["round_trip"]) >= 13 if rt else None})
    if "INCOMPLETE" in (V, S, Q):
        nxt = "INCOMPLETE: relaunch the queue"
    elif V == "GAIN_CARRIES MARGINAL" or V == "UNCLEAR":
        nxt = "row 3: a seed range first"
    elif V == "GAIN_DOES_NOT":
        nxt = "row 4: the pose share of the kept objective"
    elif S.startswith("VALID_DOWN") or Q.startswith("RAIL_BROKEN"):
        nxt = "row 2: the pose gain is paid for on the generative side"
    else:
        nxt = "row 1: the kept model moves to v5"
    print("decision row:", nxt, "| V", V, "| S", S, "| Q", Q, "|", label)
    EOF

Also confirm: `training.steps` 48,000, `train_poses` 25,600, `train_samples` 204,800, `train_fit.samples`
204,800, `split sha ok` True, `stopped_early` absent, 15 history rows, "lr equal" True; every session of
every run git dirty false; no `train_images.u8` left; the sample run's `area_bounds_px` [2642, 4662] and
`train_images` 51,200; the round trip's refit `matches` true; `git diff --quiet 5020624 HEAD --
src/strike_a_pose/train uv.lock pyproject.toml` exits 0. Look at `samples.png` and `recon_val.png` and say
in the README what they show. Report tasks used, every `STALE`, `resume` and `QUEUE_INCOMPLETE` line.

README in the style of `docs/results/032-poses-v5/README.md`: first the verdict lines (V, S, Q, the
reading P, then C0, H0, B0), any MARGINAL suffix and label in the same line as its verdict; what ran;
main table (V1, K48v5, P48v5: train poses, epochs, steps, passes per pose, test and val head, train fit,
gap, test MSE, valid count and share, KL, round-trip margin; "not recorded" or "n/a" where empty); D1 to
D7; the decision row copied from the spec; what it says; checks; run log; limits; expectation vs
outcome; **ELI5**. Ledger: a "48,000-step VAE" entry for K48v5 beside V1 in the "60-epoch models" table,
its row named "15 epochs on v5 (48,000 steps)", a paragraph after 032's, a regularity bullet, a timings
line. K48v5 does not enter the "Long horizon, arm D" table.
