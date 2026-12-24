{
const $ = id => document.getElementById(id);
const REST = { // the standing figure of demo/figure.py, body height 1, feet down, person's left at +x
  spine: [0, .10], chest: [0, .21], neck: [0, .295], head: [0, .377], shoulder: [.098, .265], hip: [.05, -.012],
  upper: .168, fore: .145, hand: .07, thigh: .245, shin: .24, toe: .06 };
const ORDER = 'pelvis spine chest neck head l_shoulder l_elbow l_wrist l_hand r_shoulder r_elbow r_wrist r_hand l_hip l_knee l_ankle l_toe r_hip r_knee r_ankle r_toe'.split(' ');
const LINKS = [[0,1],[1,2],[2,3],[3,4],[2,5],[5,6],[6,7],[2,9],[9,10],[10,11],[0,13],[13,14],[14,15],[15,16],[0,17],[17,18],[18,19],[19,20]];
const LIME = '#C8F542', BLUE = '#7FD6E8', STAGE = '#041B25';
const bytes = async u => { const r = await fetch(u); if (!r.ok) throw new Error(u + ' ' + r.status); return Uint8Array.from(atob(await r.json()), c => c.charCodeAt(0)); };
let net, tab = 'pose', body, shape = { limb: 1, torso: 1 }, worst = 0;

// ---------- drawing helpers
const fit = c => { const d = Math.min(2, devicePixelRatio || 1), w = Math.round(c.clientWidth * d), h = Math.round(c.clientHeight * d); if (c.width !== w || c.height !== h) { c.width = w; c.height = h; } const g = c.getContext('2d'); g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = STAGE; g.fillRect(0, 0, w, h); return g; };
const RAMP = Array.from({ length: 256 }, (_, i) => { const v = i / 255, m = (a, b, t) => a.map((q, k) => q + (b[k] - q) * t); return v < .45 ? m([4, 27, 37], [196, 70, 52], v / .45) : m([196, 70, 52], [255, 232, 220], (v - .45) / .55); });
const picture = img => { const { h, w } = net.info, c = document.createElement('canvas'); c.width = w; c.height = h; const g = c.getContext('2d'), d = g.createImageData(w, h);
  for (let i = 0; i < h * w; i++) { const p = RAMP[Math.max(0, Math.min(255, Math.round(img[i] * 255)))]; d.data[4 * i] = p[0]; d.data[4 * i + 1] = p[1]; d.data[4 * i + 2] = p[2]; d.data[4 * i + 3] = Math.min(255, img[i] * 1400); } g.putImageData(d, 0, 0); return c; };
const bones = (g, pts, color, wide, dots = true) => { g.lineCap = 'round'; g.lineWidth = wide; g.strokeStyle = g.fillStyle = color; for (const [a, b] of LINKS) { if (!pts[a] || !pts[b]) continue; g.beginPath(); g.moveTo(...pts[a]); g.lineTo(...pts[b]); g.stroke(); } if (dots) for (const p of pts) if (p) { g.beginPath(); g.arc(p[0], p[1], wide * 1.3, 0, 7); g.fill(); } };
const bars = z => { const g = fit($('bars')), { width: w, height: h } = $('bars'), tall = h > w; const n = 128, len = tall ? h : w, mid = (tall ? w : h) / 2, s = len / n; g.fillStyle = LIME;
  for (let i = 0; i < n; i++) { const v = Math.max(-1, Math.min(1, z[i] / 3)) * mid * .92, a = Math.min(0, v), l = Math.abs(v) + 1; tall ? g.fillRect(mid + a, i * s, l, s * .7) : g.fillRect(i * s, mid + a, s * .7, l); } };

// ---------- the figure: joints in the plane, y up, pelvis at 0,0
const dir = d => [Math.sin(d * Math.PI / 180), -Math.cos(d * Math.PI / 180)];
const make = o => { // angles from straight down, outwards positive; the second is the forearm or shin
  const p = Array(21), lean = (o.lean || 0) * Math.PI / 180, c = Math.cos(lean), s = Math.sin(lean), turn = ([x, y]) => [x * c + y * s, y * c - x * s];
  p[0] = [0, 0]; p[1] = turn(REST.spine); p[2] = turn(REST.chest); p[3] = turn(REST.neck); p[4] = turn(REST.head);
  for (const [k, side, arm, leg] of [[0, 1, o.la, o.ll], [1, -1, o.ra, o.rl]]) {
    const add = (a, d, l) => [a[0] + side * d[0] * l, a[1] + d[1] * l], a = 5 + 4 * k, b = 13 + 4 * k;
    p[a] = turn([side * REST.shoulder[0], REST.shoulder[1]]); p[a + 1] = add(p[a], dir(arm[0]), REST.upper); p[a + 2] = add(p[a + 1], dir(arm[1]), REST.fore); p[a + 3] = add(p[a + 2], dir(arm[1]), REST.hand);
    p[b] = [side * REST.hip[0], REST.hip[1]]; p[b + 1] = add(p[b], dir(leg[0]), REST.thigh); p[b + 2] = add(p[b + 1], dir(leg[1]), REST.shin); p[b + 3] = add(p[b + 2], dir(50), REST.toe);
  } return p; };
const POSES = { Star: { la: [115, 125], ra: [115, 125], ll: [28, 28], rl: [28, 28] }, Flex: { la: [92, 185], ra: [92, 185], ll: [12, 8], rl: [12, 8] }, Wave: { la: [18, 10], ra: [120, 170], ll: [6, 4], rl: [6, 4] },
  Tree: { la: [155, 200], ra: [155, 200], ll: [2, 2], rl: [62, -62] }, Lunge: { la: [90, 90], ra: [90, 90], ll: [70, 5], rl: [42, 42] }, Disco: { lean: -8, la: [150, 148], ra: [40, -60], ll: [22, 14], rl: [10, 4] }, Teapot: { lean: 12, la: [48, -62], ra: [100, 135], ll: [5, 3], rl: [5, 3] } };
const rad = part => part.slice(2, 4).map(r => r * (part[4] === 0 ? shape.limb : part[4] === 1 ? shape.torso : shape.head || 1));
const frameOf = (x0, y0, x1, y1) => { const { h, w, fit: [fh, fw] } = net.info, s = Math.min(fw / (x1 - x0), fh / (y1 - y0)); return { s, x: w / 2 - s * (x0 + x1) / 2, y: h / 2 - s * (y0 + y1) / 2 }; };
const capsule = (g, a, b, ra, rb) => { const an = Math.atan2(b[1] - a[1], b[0] - a[0]) + Math.PI / 2, c = Math.cos(an), s = Math.sin(an); g.beginPath(); g.moveTo(a[0] + c * ra, a[1] + s * ra); g.lineTo(b[0] + c * rb, b[1] + s * rb); g.lineTo(b[0] - c * rb, b[1] - s * rb); g.lineTo(a[0] - c * ra, a[1] - s * ra); g.fill(); for (const [p, r] of [[a, ra], [b, rb]]) { g.beginPath(); g.arc(p[0], p[1], r, 0, 7); g.fill(); } };
const drawBody = (g, p, map, k, color) => { g.fillStyle = color; for (const part of net.info.parts) { const [ra, rb] = rad(part); capsule(g, map(p[ORDER.indexOf(part[0])]), map(p[ORDER.indexOf(part[1])]), ra * k, rb * k); } };
const small = document.createElement('canvas');
const outline = p => { // the figure as the network's input, and how to get back
  let x0 = 9, y0 = 9, x1 = -9, y1 = -9;
  for (const part of net.info.parts) rad(part).forEach((r, i) => { const [x, y] = p[ORDER.indexOf(part[i])]; x0 = Math.min(x0, x - r); x1 = Math.max(x1, x + r); y0 = Math.min(y0, -y - r); y1 = Math.max(y1, -y + r); });
  const f = frameOf(x0, y0, x1, y1), { h, w } = net.info; small.width = w; small.height = h; const g = small.getContext('2d', { willReadFrequently: true });
  drawBody(g, p, ([x, y]) => [f.x + f.s * x, f.y - f.s * y], f.s, '#fff');
  const d = g.getImageData(0, 0, w, h).data, x = new Float32Array(h * w); for (let i = 0; i < h * w; i++) x[i] = d[4 * i + 3] > 127 ? 1 : 0; return { x, f }; };
const view = c => { const k = c.width / 1.2; return { k, map: ([x, y]) => [c.width / 2 + k * x, c.height * .52 - k * y], back: (px, py) => [(px - c.width / 2) / k, (c.height * .52 - py) / k] }; };
const readJoints = z => { const y = net.joints(z), o = []; for (let i = 0; i < 21; i++) o.push([y[3 * i], y[3 * i + 1]]); return o; };

// ---------- 1. pose a figure
const HANDLES = [4, 6, 7, 10, 11, 14, 15, 18, 19]; let held = -1;
const drawPose = () => {
  const ci = $('in'), co = $('out'), gi = fit(ci), go = fit(co), v = view(ci);
  drawBody(gi, body, v.map, v.k, '#9CC4C1');
  for (const h of HANDLES) { const [x, y] = v.map(body[h]); gi.beginPath(); gi.arc(x, y, ci.width * .017, 0, 7); gi.fillStyle = h === held ? LIME : '#FF7A63'; gi.fill(); gi.lineWidth = 2; gi.strokeStyle = STAGE; gi.stroke(); }
  const { x, f } = outline(body), z = net.encode(x), img = net.decode(z), read = readJoints(z).map(([a, b]) => [(a - f.x) / f.s, -(b - f.y) / f.s]), o = view(co);
  const { h, w } = net.info, [px, py] = o.map([-f.x / f.s, f.y / f.s]); go.imageSmoothingQuality = 'high'; go.drawImage(picture(img), px, py, w / f.s * o.k, h / f.s * o.k);
  bones(go, read.map(o.map), LIME, co.width * .006); bars(z);
  const miss = read.reduce((s, r, i) => s + Math.hypot(r[0] - body[i][0], r[1] - body[i][1]), 0) / 21 * 170; worst = Math.max(worst, miss);
  $('say').textContent = `Drag the coral dots. Average miss: ${miss.toFixed(1)} cm on a 170 cm person. Can you fool it? Your worst so far: ${worst.toFixed(1)} cm.`; };
const spin = (ids, c, a) => { const co = Math.cos(a), si = Math.sin(a); for (const i of ids) { const x = body[i][0] - c[0], y = body[i][1] - c[1]; body[i] = [c[0] + x * co - y * si, c[1] + x * si + y * co]; } };
const ang = (a, b) => Math.atan2(b[1] - a[1], b[0] - a[0]);
let lens = null; // set while the visitor's own rebuilt body is moved
const pull = (h, to) => {
  if (h === 4) { let a = ang([0, 0], to) - ang([0, 0], body[4]); const now = ang([0, 0], body[4]) + a - Math.PI / 2; if (Math.abs(Math.atan2(Math.sin(now), Math.cos(now))) < .9) spin([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [0, 0], a); return; }
  const top = h < 9 ? 5 : h < 13 ? 9 : h < 17 ? 13 : 17, A = body[top], arm = top < 13;
  if (h === top + 1) return spin([top + 1, top + 2, top + 3], A, ang(A, to) - ang(A, body[h]));
  const [l1, l2] = lens ? lens[top] : arm ? [REST.upper, REST.fore] : [REST.thigh, REST.shin], el = body[top + 1], en = body[top + 2], was = Math.sign((el[0] - A[0]) * (en[1] - A[1]) - (el[1] - A[1]) * (en[0] - A[0])) || 1;
  const d = Math.max(Math.abs(l1 - l2) + .03, Math.min(l1 + l2 - 1e-4, Math.hypot(to[0] - A[0], to[1] - A[1]))), t = ang(A, to), q = Math.acos((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d));
  const a1 = t - was * q, E = [A[0] + l1 * Math.cos(a1), A[1] + l1 * Math.sin(a1)], N = [A[0] + d * Math.cos(t), A[1] + d * Math.sin(t)]; body[top + 1] = E; body[top + 2] = N;
  const s = top === 5 || top === 13 ? 1 : -1, a2 = ang(E, N); body[top + 3] = arm ? [N[0] + REST.hand * Math.cos(a2), N[1] + REST.hand * Math.sin(a2)] : [N[0] + s * .046, N[1] - .0386]; };
const as = (who, f) => { const old = [body, shape, lens]; [body, shape, lens] = [who.body, who.shape, who.lens]; try { return f(); } finally { [body, shape, lens] = old; } };
let queued = false; const later = f => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; f(); }); } };
const at = e => { const c = $('in'), r = c.getBoundingClientRect(); return view(c).back((e.clientX - r.left) * c.width / r.width, (e.clientY - r.top) * c.height / r.height); };
$('in').addEventListener('pointerdown', e => { if (tab !== 'pose' || !net) return; const p = at(e); let b = .13; held = -1; for (const h of HANDLES) { const d = Math.hypot(p[0] - body[h][0], p[1] - body[h][1]); if (d < b) { b = d; held = h; } } if (held >= 0) { $('in').setPointerCapture(e.pointerId); later(drawPose); } });
$('in').addEventListener('pointermove', e => { if (tab === 'pose' && held >= 0) { pull(held, at(e)); later(drawPose); } });
for (const n of ['pointerup', 'pointercancel']) $('in').addEventListener(n, () => { if (held >= 0) { held = -1; later(drawPose); } });
for (const id of ['limb', 'torso']) $(id).addEventListener('input', () => { shape[id] = +$(id).value; later(drawPose); });
$('presets').innerHTML = Object.keys(POSES).map(k => `<button data-k="${k}">${k}</button>`).join('');
$('presets').addEventListener('click', e => { const k = e.target.dataset.k; if (k && net) { body = make(POSES[k]); worst = 0; drawPose(); } });

// ---------- 2. your photo
let shot = null, reader = null; const wait = ms => new Promise(r => setTimeout(r, matchMedia('(prefers-reduced-motion:reduce)').matches ? 0 : ms));
const step = n => [...$('steps').children].forEach((li, i) => li.classList.toggle('on', i < n));
const loadReader = async () => { if (reader) return reader; const m = await import('./mp/vision_bundle.js');
  reader = await m.PoseLandmarker.createFromOptions({ wasmLoaderPath: new URL('mp/vision_wasm_internal.js', document.baseURI).href, wasmBinaryPath: new URL('mp/vision_wasm_internal.wasm', document.baseURI).href }, { baseOptions: { modelAssetBuffer: await bytes('mp/reader.json'), delegate: 'CPU' }, runningMode: 'IMAGE', numPoses: 1, outputSegmentationMasks: true, minPoseDetectionConfidence: .4 }); return reader; };
const biggest = (m, W, H) => { const lab = new Int32Array(W * H); let best = 0, id = 0, keep = 0; for (let i = 0; i < W * H; i++) { if (!m[i] || lab[i]) continue; id++; let n = 0; const st = [i]; lab[i] = id; while (st.length) { const p = st.pop(), x = p % W; n++; for (const q of [p - W, p + W, x ? p - 1 : -1, x < W - 1 ? p + 1 : -1]) if (q >= 0 && q < W * H && m[q] && !lab[q]) { lab[q] = id; st.push(q); } } if (n > best) { best = n; keep = id; } } return { m: lab.map(v => +(v === keep && keep > 0)), n: best }; };
const place = (c, W, H) => { const k = Math.min(c.width / W, c.height / H); return { k, x: (c.width - W * k) / 2, y: (c.height - H * k) / 2 }; };
const tint = (m, W, H, rgb, a) => { const c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d'), d = g.createImageData(W, H); for (let i = 0; i < W * H; i++) if (m[i]) d.data.set([...rgb, a], 4 * i); g.putImageData(d, 0, 0); return c; };
const drawPhoto = (stage = 5) => { const ci = $('in'), co = $('out'), gi = fit(ci), go = fit(co);
  if (!shot) { gi.fillStyle = '#9CC4C1'; gi.textAlign = 'center'; gi.font = `${ci.width * .05}px "Alegreya Sans",sans-serif`; gi.fillText('Your photo goes here', ci.width / 2, ci.height / 2); fit($('bars')); return; }
  $('c-in').textContent = stage >= 3 && shot.mask ? 'All the network sees' : 'Your photo';
  const { W, H } = shot, p = place(ci, W, H); if (stage < 3 || !shot.mask) gi.drawImage(shot.pic, p.x, p.y, W * p.k, H * p.k);
  if (stage === 2 && shot.mask) { gi.fillStyle = 'rgba(4,27,37,.72)'; gi.fillRect(0, 0, ci.width, ci.height); const c = tint(shot.mask, W, H, [255, 255, 255], 255), g = c.getContext('2d'); g.globalCompositeOperation = 'source-in'; g.drawImage(shot.pic, 0, 0); gi.drawImage(c, p.x, p.y, W * p.k, H * p.k); }
  if (stage >= 3 && shot.mask) gi.drawImage(tint(shot.mask, W, H, [156, 196, 193], 255), p.x, p.y, W * p.k, H * p.k);
  if (stage >= 4 && shot.z) bars(seen().z); else fit($('bars'));
  if (stage >= 5 && shot.z) { const o = place(co, W, H), now = seen(), f = now.f, on = $('over').getAttribute('aria-pressed') === 'true', map = ([x, y]) => [o.x + (x - f.x) / f.s * o.k, o.y + (y - f.y) / f.s * o.k];
    if (on) { go.drawImage(shot.pic, o.x, o.y, W * o.k, H * o.k); go.fillStyle = 'rgba(4,27,37,.45)'; go.fillRect(0, 0, co.width, co.height); }
    const [px, py] = map([0, 0]); go.globalAlpha = on ? .85 : 1; go.imageSmoothingQuality = 'high'; go.drawImage(picture(now.img), px, py, net.info.w / f.s * o.k, net.info.h / f.s * o.k); go.globalAlpha = 1;
    if ($('check').getAttribute('aria-pressed') === 'true') bones(go, shot.google.map(q => q && [o.x + q[0] * o.k, o.y + q[1] * o.k]), BLUE, co.width * .005);
    bones(go, now.read.map(map), LIME, co.width * .006);
    for (const [x, y] of dots()) { go.beginPath(); go.arc(x, y, co.width * .017, 0, 7); go.fillStyle = '#FF7A63'; go.fill(); go.lineWidth = 2; go.strokeStyle = STAGE; go.stroke(); } } };
const dots = () => { const c = $('out'), o = place(c, shot.W, shot.H), m = shot.me; return HANDLES.map(h => { const [x, y] = m ? [m.px + m.body[h][0] * m.L, m.py - m.body[h][1] * m.L] : [(seen().read[h][0] - seen().f.x) / seen().f.s, (seen().read[h][1] - seen().f.y) / seen().f.s]; return [o.x + x * o.k, o.y + y * o.k]; }); };
const G = { 5: 11, 6: 13, 7: 15, 9: 12, 10: 14, 11: 16, 13: 23, 14: 25, 15: 27, 17: 24, 18: 26, 19: 28 };
const LINK = { 5: ['upper', 'fore'], 9: ['upper', 'fore'], 13: ['thigh', 'shin'], 17: ['thigh', 'shin'] };
const movable = () => { const pts = shot.read.map(([x, y]) => [(x - shot.f.x) / shot.f.s, (y - shot.f.y) / shot.f.s]), d = (a, b) => Math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]);
  // photo pixels per body height: from the limbs that look longest, so a limb pointing at the camera does not shrink the figure
  const r = [d(0, 3) / .295]; for (const [t, [a, b]] of Object.entries(LINK)) r.push(d(+t, +t + 1) / REST[a], d(+t + 1, +t + 2) / REST[b]); r.sort((a, b) => a - b); const L = r[Math.floor(r.length * .7)], [px, py] = pts[0];
  const b = pts.map(([x, y]) => [(x - px) / L, (py - y) / L]), sh = net.shape(shot.z), ln = {}; for (const [t, [m, n]] of Object.entries(LINK)) ln[t] = [Math.max(d(+t, +t + 1) / L, .7 * REST[m]), Math.max(d(+t + 1, +t + 2) / L, .7 * REST[n])];
  return { body: b, shape: { limb: sh[0], torso: sh[1], head: sh[2] }, lens: ln, L, px, py }; };
const seen = () => (shot.now) || { z: shot.z, img: shot.img, read: shot.read, f: shot.f };
const wasMoved = () => { $('over').setAttribute('aria-pressed', 'false'); $('check').setAttribute('aria-pressed', 'false'); $('back').disabled = false; };
const movePhotoBody = (h, to) => { const m = shot.me ||= movable(); as(m, () => { pull(h, to); const { x, f } = outline(body), z = net.encode(x); // outline() frames in body units, y up
    shot.now = { z, img: net.decode(z), read: readJoints(z), f: { s: f.s / m.L, x: f.x - f.s * m.px / m.L, y: f.y - f.s * m.py / m.L } }; }); wasMoved(); $('say').textContent = 'You are moving the rebuilt body. The photo on the left stays put, so this is no copy: every frame is redrawn from 128 new numbers.'; drawPhoto(); };
const editNumbers = (i, v) => { const o = seen(), z = Float32Array.from(o.z); z[i] = v; shot.now = { z, img: net.decode(z), read: readJoints(z), f: o.f }; shot.me = null; wasMoved(); $('say').textContent = 'You changed the numbers by hand. The body changes with them, because it is drawn from nothing else.'; drawPhoto(); };
const usePhoto = async file => { const say = t => { $('say').textContent = t; }; $('over').disabled = $('check').disabled = true;
  try { const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' }), k = Math.min(1, 640 / Math.max(bmp.width, bmp.height)), W = Math.round(bmp.width * k), H = Math.round(bmp.height * k), pic = document.createElement('canvas'); pic.width = W; pic.height = H; pic.getContext('2d').drawImage(bmp, 0, 0, W, H);
    shot = { W, H, pic }; $('back').disabled = true; $('over').setAttribute('aria-pressed', 'true'); step(1); drawPhoto(1); say(reader ? 'Finding the person…' : 'Loading the cut-out tool, about 15 MB the first time…'); await wait(60);
    const r = (await loadReader()).detect(pic), lm = r.landmarks[0]; if (!lm || !r.segmentationMasks?.[0]) { say('No person found. Try a photo with the whole body in view.'); return; }
    const sm = r.segmentationMasks[0], raw = sm.getAsFloat32Array(), mw = sm.width, mh = sm.height, m = new Uint8Array(W * H); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) m[y * W + x] = raw[Math.floor(y * mh / H) * mw + Math.floor(x * mw / W)] > .5 ? 1 : 0; sm.close?.();
    const big = biggest(m, W, H); if (big.n < 400) { say('The person is too small in this photo. Try a closer one.'); return; }
    shot.mask = big.m; step(2); drawPhoto(2); say('The person is cut out of the background.'); await wait(1100);
    let x0 = W, y0 = H, x1 = 0, y1 = 0; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (big.m[y * W + x]) { x0 = Math.min(x0, x); x1 = Math.max(x1, x + 1); y0 = Math.min(y0, y); y1 = Math.max(y1, y + 1); }
    shot.f = frameOf(x0, y0, x1, y1); step(3); drawPhoto(3); say('Face, clothes and background are gone. This is all the network gets.'); await wait(1300);
    const { h, w } = net.info, x = new Float32Array(h * w); for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) { let s = 0, n = 0; for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) { const u = Math.floor((j + (a + .5) / 4 - shot.f.x) / shot.f.s), v = Math.floor((i + (b + .5) / 4 - shot.f.y) / shot.f.s); n++; if (u >= 0 && v >= 0 && u < W && v < H) s += big.m[v * W + u]; } x[i * w + j] = s * 2 >= n ? 1 : 0; }
    shot.z = net.encode(x); shot.img = net.decode(shot.z); shot.read = readJoints(shot.z); step(4); drawPhoto(4); say('The outline is now 128 numbers.'); await wait(1100);
    shot.google = Array(21).fill(null); for (const [a, b] of Object.entries(G)) shot.google[a] = [lm[b].x * W, lm[b].y * H];
    let s = 0; for (const a of Object.keys(G)) { const q = shot.read[a], g = shot.google[a]; s += Math.hypot((q[0] - shot.f.x) / shot.f.s - g[0], (q[1] - shot.f.y) / shot.f.s - g[1]); }
    const tall = 114 / shot.f.s, off = s / 12 / Math.max(tall, y1 - y0) * 100, feet = Math.min(lm[27].visibility, lm[28].visibility) < .4 || lm[27].y > 1 || lm[28].y > 1;
    shot.off = off; step(5); drawPhoto(5); $('over').disabled = $('check').disabled = false;
    say((feet ? 'Your feet seem to be out of view, so the legs are a guess. ' : '') + `Your body, rebuilt from 128 numbers. Its joints sit ${off.toFixed(0)} % of the body’s height away from Google’s reader on average. Now drag its coral dots.`); $('out').style.touchAction = $('bars').style.touchAction = 'none';
  } catch (err) { console.error(err); say('That photo could not be processed here. Try another one, or another browser.'); } };
$('file').addEventListener('change', e => { if (e.target.files[0] && net) usePhoto(e.target.files[0]); e.target.value = ''; });
for (const id of ['over', 'check']) $(id).addEventListener('click', () => { $(id).setAttribute('aria-pressed', $(id).getAttribute('aria-pressed') !== 'true'); drawPhoto(); });

let grab = -1, paint = false; const spot = (c, e) => { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) * c.width / r.width, (e.clientY - r.top) * c.height / r.height]; };
const ready = () => tab === 'photo' && shot && shot.google;
$('out').addEventListener('pointerdown', e => { if (!ready()) return; const [x, y] = spot($('out'), e); let b = $('out').width * .09; grab = -1; dots().forEach(([u, v], i) => { const d = Math.hypot(x - u, y - v); if (d < b) { b = d; grab = HANDLES[i]; } }); if (grab >= 0) $('out').setPointerCapture(e.pointerId); });
$('out').addEventListener('pointermove', e => { if (grab < 0 || !ready()) return; const [x, y] = spot($('out'), e), o = place($('out'), shot.W, shot.H); later(() => { const m = shot.me ||= movable(); if (grab >= 0) movePhotoBody(grab, [((x - o.x) / o.k - m.px) / m.L, (m.py - (y - o.y) / o.k) / m.L]); }); });
const setBar = e => { const c = $('bars'), [x, y] = spot(c, e), tall = c.height > c.width, i = Math.floor(tall ? y / c.height * 128 : x / c.width * 128), mid = (tall ? c.width : c.height) / 2, v = ((tall ? x : y) - mid) / mid / .92 * 3; if (i >= 0 && i < 128) later(() => editNumbers(i, Math.max(-3, Math.min(3, v)))); };
$('bars').addEventListener('pointerdown', e => { if (ready()) { paint = true; $('bars').setPointerCapture(e.pointerId); setBar(e); } }); $('bars').addEventListener('pointermove', e => { if (paint && ready()) setBar(e); });
for (const n of ['pointerup', 'pointercancel']) { $('out').addEventListener(n, () => { grab = -1; }); $('bars').addEventListener(n, () => { paint = false; }); }
$('back').onclick = () => { shot.now = shot.me = null; $('back').disabled = true; $('over').setAttribute('aria-pressed', 'true'); $('say').textContent = 'Back to the pose in your photo.'; drawPhoto(); };

// ---------- 3. blend
let codes = [], A = 0, B = 1, playing = 0;
const show = (g, c, z, x, y, w) => g.drawImage(picture(net.decode(z)), x, y, w, w * 4 / 3);
const drawBlend = () => { const ci = $('in'), co = $('out'), gi = fit(ci), go = fit(co), t = +$('mix').value, z = codes[A].map((v, i) => v * (1 - t) + codes[B][i] * t), w = ci.width / 2;
  [A, B].forEach((c, i) => { show(gi, ci, codes[c], i * w, (ci.height - w * 4 / 3) / 2, w); gi.fillStyle = '#E6F5F2'; gi.font = `700 ${ci.width * .06}px "Alegreya Sans",sans-serif`; gi.textAlign = 'center'; gi.fillText('AB'[i], (i + .5) * w, ci.height * .97); });
  const W = co.height * .75; show(go, co, z, (co.width - W) / 2, 0, W); bars(z); $('say').textContent = `${Math.round((1 - t) * 100)} % A and ${Math.round(t * 100)} % B. Every body in between is drawn live from the mixed numbers.`; };
$('mix').addEventListener('input', () => later(drawBlend));
$('nextA').onclick = () => { do A = (A + 1) % codes.length; while (A === B); drawBlend(); }; $('nextB').onclick = () => { do B = (B + 1) % codes.length; while (A === B); drawBlend(); };
const loop = t0 => { const tick = t => { if (!playing || tab !== 'blend') { playing = 0; $('play').setAttribute('aria-pressed', false); return; } $('mix').value = .5 - .5 * Math.cos((t - t0) / 1400); drawBlend(); requestAnimationFrame(tick); }; requestAnimationFrame(tick); };
$('play').onclick = () => { playing = !playing; $('play').setAttribute('aria-pressed', !!playing); if (playing) loop(performance.now()); };

// ---------- 4. dice
const tally = { plain: [0, 0], learned: [0, 0] }; let rolls = null;
const drawDice = () => { [['in', 'plain'], ['out', 'learned']].forEach(([id, k]) => { const c = $(id), g = fit(c), w = Math.min(c.width / 3, c.height * .5 * .75), h = w * 4 / 3, gap = (c.width - 3 * w) / 2;
  rolls[k].forEach((r, i) => { const x = (i % 3) * w + gap, y = (i / 3 | 0) * h + (c.height - 2 * h) / 2; g.drawImage(picture(r.img), x, y, w, h); g.strokeStyle = r.ok ? LIME : '#5E8F99'; g.lineWidth = r.ok ? 4 : 1; g.strokeRect(x + 3, y + 3, w - 6, h - 6); }); });
  bars(rolls.learned[0].z); const pc = k => `${tally[k][0]} of ${tally[k][1]}`; $('say').textContent = `Bodies that pass the outline check, framed in green: plain random ${pc('plain')}, learned random ${pc('learned')}.`; };
const roll = () => { rolls = {}; for (const k of ['plain', 'learned']) rolls[k] = Array.from({ length: 6 }, () => { const z = net[k](), img = net.decode(z), ok = net.valid(img); tally[k][0] += ok; tally[k][1]++; return { z, img, ok }; }); drawDice(); };
$('roll').onclick = roll;

// ---------- tabs and start
const CAP = { pose: ['You pose it', 'The network redraws it'], photo: ['Your photo', 'Rebuilt from 128 numbers'], blend: ['Two bodies', 'The body in between'], dice: ['Plain random numbers', 'Learned random numbers'] };
const redraw = () => net && ({ pose: drawPose, photo: () => drawPhoto(), blend: drawBlend, dice: () => rolls ? drawDice() : roll() })[tab]();
const go = t => { tab = CAP[t] ? t : 'pose'; for (const k of Object.keys(CAP)) { $('t-' + k).setAttribute('aria-selected', k === tab); $('p-' + k).hidden = k !== tab; } [$('c-in').textContent, $('c-out').textContent] = CAP[tab]; $('in').style.cursor = tab === 'pose' ? 'grab' : ''; $('in').style.touchAction = tab === 'pose' ? 'none' : 'auto'; $('out').style.touchAction = $('bars').style.touchAction = tab === 'photo' && shot?.google ? 'none' : 'auto';
  if (tab === 'photo') $('say').textContent = shot ? 'Your last photo.' : 'Take a photo or choose one. Then watch each step.'; redraw(); };
for (const k of Object.keys(CAP)) $('t-' + k).onclick = () => { history.replaceState(null, '', '#' + k); go(k); };
addEventListener('hashchange', () => go(location.hash.slice(1)));
(async () => { try { const [i, b] = await Promise.all([fetch('net.json').then(r => r.json()), bytes('weights.json')]); net = new PoseNet(i, b.buffer); }
  catch (err) { console.error(err); $('say').textContent = 'The network could not be loaded. Please reload the page.'; return; }
  body = make(POSES.Disco); codes = Object.values(POSES).map(p => net.encode(outline(make(p)).x)); go(location.hash.slice(1) || 'pose'); const ro = new ResizeObserver(() => later(redraw)); ro.observe($('stage')); })();
window.demo = { usePhoto, get net() { return net; }, get shot() { return shot; }, get body() { return body; } };
}
