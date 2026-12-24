# Browser demo

A small network trained on a licence-free capsule figure. It reads an outline, keeps 128 numbers, and gives back the body and 21 joints. It is not the research model, and the research scores do not apply to it.

## Build

1. `uv run python demo/train_demo.py runs/demo-net --images 160000 --minutes 95`
2. Put these MediaPipe files (`@mediapipe/tasks-vision` 0.10.21, Apache-2.0) in `demo/web/mp/`: `vision_bundle.mjs` renamed to `vision_bundle.js`, `vision_wasm_internal.js` and `vision_wasm_internal.wasm`.
3. Put `pose_landmarker_lite.task` in `demo/build/`.
4. `uv run python demo/export_web.py runs/demo-net/demo.pt`, then `uv run python demo/pack_web.py`
5. `node demo/check_web.cjs runs/demo-net` compares the browser code with PyTorch.
6. Serve `demo/web/` with any static server.

## Results of the 95-minute run (15,478 steps, held-out figures)

| Outline | Picture error (MSE) | Mean joint error, pixels of 128 x 96 |
|---|---|---|
| Clean | 0.00276 | 2.51 |
| Rough, like a photo cut-out | 0.00456 | 2.77 |

## Not in git

- Weights, MediaPipe files and the opening example (`web/sample.*`). The private preview page holds the current copies.
- The opening example is a Santa drawing of unknown origin. Replace it before the page goes public. Its joints and body parts for bending the outline were marked by hand (`bend` and `parts` in `sample.json`).
- Without `sample.*` the page opens on an empty panel and still works.

## Traps

- MediaPipe's mask reader crashes when the picture width is not a multiple of 4, and hangs on the next call. `app.js` rounds the width, and `reader.js` runs it in a worker with a time limit.
- Some page hosts refuse `.bin` and `.task` files, so both are shipped as text.
