# Predecessor: `Conv_AE-Human_Pose`

This project replaces `Conv_AE-Human_Pose` (2023, revived July 2026). That repository is archived,
read-only and private. This page keeps what is still useful from it. Its code was not imported.

## What it was

- **2023**: a convolutional variational autoencoder (24-number latent, TensorFlow) trained on rendered
  images of a posed body model, 8 camera views per pose, about 10,000 images made with a desktop
  viewer. Best recorded training loss about 83.86 (reconstruction).
- **July 2026**: a revival with a scripted, seeded dataset generator, a training command, tests and
  an acceptance test called the Reproduction Gate. The work stayed on the branch
  `claude/conv-ae-t021-kaggle-run-k4orxv` (last commit `8e00220`) and never reached `master`
  (last commit `721e457`).

## How it ended: the Reproduction Gate failed

Run of 2026-07-10, seed 42, 1,251 poses (1,126 train, 125 held out):

| Criterion | Value | Needed | Result |
|---|---|---|---|
| Reconstruction loss, held out | 155.86 | at most 84.0 | fail |
| Image similarity (SSIM), held out | 0.948 | at least 0.90 | pass |
| Linear model from pose to latent, R² | 0.082 | above 0.1 | fail |

The training loss was 48.01, about a third of the held-out loss, so the model overfitted. Early
stopping was added afterwards, but the gate was never run again.

These losses are sums over an image under another formula, renderer and body model. **Never compare
them with a number from this project.**

## Decisions, and where they stand here

| # | Decision there | Here |
|---|---|---|
| 0001 | Generate a new, scripted and seeded dataset instead of training on the 17.5 GB original: its random state is lost and its images are far larger than training needs | Kept as a principle |
| 0002 | TensorFlow to reproduce the old result, PyTorch for new models; compare across the two only with framework-independent metrics | PyTorch only |
| 0003 | Never commit or redistribute the licensed body-model files | Kept; see [`../data-assets.md`](../data-assets.md) |
| 0004 | No R² value was ever recorded in 2023: the notebook's regression fitted a toy example, not the real data. Say so instead of inventing a target | Not used |
| 0005 | The 83.86 loss is a training-set number, because nothing was held out in 2023. Report held-out and training loss side by side | Train fit and test error are reported together since slice 026 |
| 0006 | One layer of the 2023 decoder was never connected to the output. Leave it out of the rebuild and document it | Not used |

## Lessons

- Hold out data from the first run. The 2023 result cannot say whether the model generalised.
- Few distinct poses overfit. Slices 029 and 032 measured the same effect here.
- Keep the best held-out weights, not the last ones, unless a run is designed otherwise.
- Never done there: recovering a body pose from images by optimising through the trained model.
