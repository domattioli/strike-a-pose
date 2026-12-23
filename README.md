<h1 align="center">strike-a-pose</h1>

<p align="center"><strong>One small neural network that turns a picture of a human body into 128 numbers, reads the 3D pose from them, and redraws the body.</strong></p>

<p align="center"><img src="docs/assets/hero.png" width="860" alt="Labelled grid. Rows: input, redrawn body, joints read from the code, bodies invented from plain and from learned random numbers. Columns: four bodies."></p>

<p align="center">
  <a href="https://github.com/domattioli/strike-a-pose/actions/workflows/ci.yml"><img src="https://github.com/domattioli/strike-a-pose/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial%20%2B%20no--AI-blue" alt="License: PolyForm Noncommercial plus no-AI term"></a>
</p>

## Table of Contents

- [Status & Roadmap](#status--roadmap)
- [Results](#results)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [License](#license)

## Status & Roadmap

The training is finished, after 35 research slices.
Two of the three goals are met as written. The third, inventing new bodies, needs a small second part.

The goal was one code of at most 128 numbers that does all three jobs. The project replaces a
2023 autoencoder whose result could not be reproduced. Its [history and
lessons](docs/predecessor/README.md) are kept here.

## Results

The final model is called K48v5. It was trained on 25,600 synthetic poses, each seen from 8 cameras.
The first two rows are measured on poses the model never saw.

| Job | Measure | Goal | Final model | Met? |
|---|---|---|---|---|
| Read the pose | Mean 3D joint error (test) | at most 80 mm | **51.9 mm** | yes |
| Redraw the image | Mean squared error (test) | at most 0.00164 | **0.00147** | yes |
| Invent a body | Valid outlines, plain random codes | at least 56 % | **33.4 %** | no |
| Invent a body, with a second part | Valid outlines, learned random codes | at least 56 % | **66.4 %** | not the original goal |

A plain random code often lands where no real body sits, a known weakness of this kind of model. The second part
is a mixture of 50 Gaussians fitted to the codes of the training images. It passed a mark fixed in advance
([slice 035](docs/results/035-fitted-prior-v5/README.md)). Stray limbs still occur.

What moved the numbers:

- **More distinct poses helped most.** Four times as many poses at equal training length cut the
  joint error from 64.8 to 51.9 mm and the redrawing error by 13 %.
- **The jobs compete.** The best inventor on record (59.0 % valid) reads poses with a 133 mm error.
- **Some results stayed open.** A stronger latent penalty raised valid bodies from 33.4 to 41.3 %,
  short of the 9-point gain fixed in advance as the bar.

Every run's configuration, metrics and verdict is in [`docs/results/`](docs/results/).
The [results ledger](docs/reference/results-ledger.md) lists the models side by side.

## How it works

1. **Data.** A generator draws random joint angles, poses the SMPL body model and renders it as a
   shaded grey image, 256 × 192 pixels, from 8 cameras.
2. **Model.** A convolutional variational autoencoder squeezes each image into 128 numbers and
   redraws it. A small pose head learns to read the 3D joints from the same numbers.
3. **Checks.** Images are split by pose, so no test pose appears in training. The later slices fix
   their rules, bars and sample sizes in [`specs/`](specs/) before each run.

## Installation

Requires Python 3.11 or later and [uv](https://docs.astral.sh/uv/). A GPU is not needed.

```bash
git clone https://github.com/domattioli/strike-a-pose
cd strike-a-pose
uv sync --locked
```

## Quick start

This runs on the small test dataset in the repository, with no licensed files:

```bash
# check the dataset
uv run strike-a-pose-data validate tests/fixtures/smpl_fixture
# train a tiny autoencoder, then read poses from its codes
uv run strike-a-pose-train --config configs/ae_fixture.yaml
uv run strike-a-pose-eval probe --config configs/probe_fixture.yaml \
    --checkpoint "$(ls -d runs/ae-fixture-* | tail -1)/checkpoint.pt"
```

Metrics and pictures land in `runs/`. The tiny run shows that the pipeline works; its numbers mean
nothing. Full datasets need the SMPL body model, which you must
[obtain yourself](docs/data-assets.md). [`docs/usage.md`](docs/usage.md) covers every command.

## Limitations

- **Synthetic images only.** The model has never been tested on photographs or on flat outlines.
- **One body.** Every image shows the same average body shape, from 8 fixed cameras.
- **Unusual poses.** Joint angles are random, so ordinary standing poses are rare in the data.
- **"Valid" is a weak test.** It checks that an outline has a plausible size and is in one piece.
  It does not check that the body looks human.
- **The second part is an experiment.** The evaluation tool fits it but does not save it as a ready sampler.
- **One training run.** How much a second run of the final model would differ is not known.

The trained weights are not published, because the licence position of weights trained on SMPL
renders is not settled. The configurations let you train them again.

## Documentation

- [Usage](docs/usage.md): every command and option
- [Results history](docs/results-history.md): slices 001 to 021 in detail
- [Results ledger](docs/reference/results-ledger.md): the key numbers in one place
- [Roadmap and slice log](specs/roadmap.md): what was tried, in order
- [Data assets](docs/data-assets.md): how to get SMPL and AMASS

## License

[PolyForm Noncommercial 1.0.0](LICENSE) **plus an additional
[No-AI/ML-training term](LICENSE-AI.md)**. SMPL and AMASS are third-party assets under their own
non-commercial research licences.
