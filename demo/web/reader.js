// Google's MediaPipe in the background, so a slow or stuck photo can never freeze the page.
let reader;
const bytes = async u => { const r = await fetch(u); if (!r.ok) throw new Error(u + ' ' + r.status); return Uint8Array.from(atob(await r.json()), c => c.charCodeAt(0)); };
onmessage = async ({ data: { base, photo } }) => {
  try {
    if (!reader) {
      const at = f => new URL('mp/' + f, base).href, m = await import(at('vision_bundle.js'));
      reader = await m.PoseLandmarker.createFromOptions({ wasmLoaderPath: at('vision_wasm_internal.js'), wasmBinaryPath: at('vision_wasm_internal.wasm') }, { baseOptions: { modelAssetBuffer: await bytes(at('reader.json')), delegate: 'CPU' }, runningMode: 'IMAGE', numPoses: 1, outputSegmentationMasks: true, minPoseDetectionConfidence: .4 });
    }
    postMessage({ ready: true });
    const r = reader.detect(photo), lm = r.landmarks[0], s = r.segmentationMasks?.[0];
    if (!lm || !s) return postMessage({ done: true });
    const raw = s.getAsFloat32Array(), W = photo.width, H = photo.height, mask = new Uint8Array(W * H);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) mask[y * W + x] = raw[Math.floor(y * s.height / H) * s.width + Math.floor(x * s.width / W)] > .5 ? 1 : 0;
    s.close();
    postMessage({ done: true, mask, lm: lm.map(({ x, y, visibility }) => ({ x, y, visibility })) });
  } catch (e) { postMessage({ error: String(e?.message || e) }); }
};
