{
const $ = id => document.getElementById(id);
const REST = { // the standing figure of demo/figure.py, body height 1, feet down, person's left at +x
  spine: [0, .10], chest: [0, .21], neck: [0, .295], head: [0, .377], shoulder: [.098, .265], hip: [.05, -.012],
  upper: .168, fore: .145, hand: .07, thigh: .245, shin: .24, toe: .06 };
const ORDER = 'pelvis spine chest neck head l_shoulder l_elbow l_wrist l_hand r_shoulder r_elbow r_wrist r_hand l_hip l_knee l_ankle l_toe r_hip r_knee r_ankle r_toe'.split(' ');
const LINKS = [[0,1],[1,2],[2,3],[3,4],[2,5],[5,6],[6,7],[7,8],[2,9],[9,10],[10,11],[11,12],[0,13],[13,14],[14,15],[15,16],[0,17],[17,18],[18,19],[19,20]];
const LIME = '#C8F542', BLUE = '#7FD6E8', STAGE = '#041B25';
const bytes = async u => { const r = await fetch(u); if (!r.ok) throw new Error(u + ' ' + r.status); return Uint8Array.from(atob(await r.json()), c => c.charCodeAt(0)); };
let net, tab = 'photo', body, shape = { limb: 1, torso: 1 }, worst = 0;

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
  $('say').textContent = `Drag the dots. Can you fool it? Off by ${miss.toFixed(1)} cm, worst ${worst.toFixed(1)} cm.`; };
const spin = (ids, c, a) => { const co = Math.cos(a), si = Math.sin(a); for (const i of ids) { const x = body[i][0] - c[0], y = body[i][1] - c[1]; body[i] = [c[0] + x * co - y * si, c[1] + x * si + y * co]; } };
const ang = (a, b) => Math.atan2(b[1] - a[1], b[0] - a[0]);
let lens = null; // set while the visitor's own rebuilt body is moved
const pull = (h, to) => {
  if (h === 4) { let a = ang([0, 0], to) - ang([0, 0], body[4]); const now = ang([0, 0], body[4]) + a - Math.PI / 2; if (Math.abs(Math.atan2(Math.sin(now), Math.cos(now))) < .9) spin([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [0, 0], a); return; }
  const top = h < 9 ? 5 : h < 13 ? 9 : h < 17 ? 13 : 17, A = body[top], arm = top < 13;
  if (h === top + 1) return spin([top + 1, top + 2, top + 3], A, ang(A, to) - ang(A, body[h]));
  const [l1, l2] = lens ? lens[top] : arm ? [REST.upper, REST.fore] : [REST.thigh, REST.shin], el = body[top + 1], en = body[top + 2], was = Math.sign((el[0] - A[0]) * (en[1] - A[1]) - (el[1] - A[1]) * (en[0] - A[0])) || 1;
  const d = Math.max(Math.abs(l1 - l2) + .03, Math.min(l1 + l2 - 1e-4, Math.hypot(to[0] - A[0], to[1] - A[1]))), t = ang(A, to), q = Math.acos((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d));
  const a1 = t - was * q, E = [A[0] + l1 * Math.cos(a1), A[1] + l1 * Math.sin(a1)], N = [A[0] + d * Math.cos(t), A[1] + d * Math.sin(t)]; const foot = [body[top + 3][0] - en[0], body[top + 3][1] - en[1]]; body[top + 1] = E; body[top + 2] = N;
  const s = top === 5 || top === 13 ? 1 : -1, a2 = ang(E, N); body[top + 3] = arm ? [N[0] + REST.hand * Math.cos(a2), N[1] + REST.hand * Math.sin(a2)] : lens ? [N[0] + foot[0], N[1] + foot[1]] : [N[0] + s * .046, N[1] - .0386]; };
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
$('in').addEventListener('click', () => { if (tab === 'photo' && !shot) $('file').click(); });
for (const n of ['dragover', 'dragleave', 'drop']) document.addEventListener(n, e => { e.preventDefault(); $('in').classList.toggle('drop', n === 'dragover' && tab === 'photo'); const f = n === 'drop' && e.dataTransfer.files[0]; if (f && net) { go('photo'); usePhoto(f); } });
let shot = null, reader = null, oops = null; const wait = ms => new Promise(r => setTimeout(r, matchMedia('(prefers-reduced-motion:reduce)').matches ? 0 : ms));
const step = n => [...$('steps').children].forEach((li, i) => li.classList.toggle('on', i < n));
const stopReader = () => { reader?.terminate(); reader = null; };
// one photo to the background reader; gives up loudly instead of hanging: 90 s to load the first time, 20 s to read a photo
const readPhoto = (photo, onReady) => new Promise((ok, no) => {
  reader ||= new Worker('reader.js'); let clock; const give = (f, v) => { clearTimeout(clock); f(v); }, limit = (ms, t) => { clearTimeout(clock); clock = setTimeout(() => { stopReader(); no(new Error(t)); }, ms); };
  limit(90000, 'the cut-out tool took too long to load.'); reader.onerror = e => { stopReader(); give(no, new Error(e.message || 'the cut-out tool did not start.')); };
  reader.onmessage = ({ data }) => { if (data.ready) { onReady(); limit(20000, 'the cut-out took too long.'); } else if (data.error) { stopReader(); give(no, new Error(data.error)); } else give(ok, data); };
  reader.postMessage({ base: document.baseURI, photo }, [photo]); });
const biggest = (m, W, H) => { const lab = new Int32Array(W * H); let best = 0, id = 0, keep = 0; for (let i = 0; i < W * H; i++) { if (!m[i] || lab[i]) continue; id++; let n = 0; const st = [i]; lab[i] = id; while (st.length) { const p = st.pop(), x = p % W; n++; for (const q of [p - W, p + W, x ? p - 1 : -1, x < W - 1 ? p + 1 : -1]) if (q >= 0 && q < W * H && m[q] && !lab[q]) { lab[q] = id; st.push(q); } } if (n > best) { best = n; keep = id; } } return { m: lab.map(v => +(v === keep && keep > 0)), n: best }; };
const place = (c, W, H) => { const k = Math.min(c.width / W, c.height / H); return { k, x: (c.width - W * k) / 2, y: (c.height - H * k) / 2 }; };
const tint = (m, W, H, rgb, a) => { const c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d'), d = g.createImageData(W, H); for (let i = 0; i < W * H; i++) if (m[i]) d.data.set([...rgb, a], 4 * i); g.putImageData(d, 0, 0); return c; };
const drawPhoto = (stage = 5) => { if (tab !== 'photo') return; const ci = $('in'), co = $('out'), gi = fit(ci), go = fit(co);
  if (!shot) { gi.fillStyle = '#9CC4C1'; gi.textAlign = 'center'; gi.font = `${ci.width * .05}px "Alegreya Sans",sans-serif`; (oops || ['Click or drop', 'a photo here']).forEach((t, i) => gi.fillText(t, ci.width / 2, ci.height / 2 + i * ci.width * .075)); fit($('bars')); return; }
  $('c-in').textContent = stage >= 3 && shot.mask ? 'All the network sees' : 'Your photo';
  const { W, H } = shot, p = place(ci, W, H); if (stage < 3 || !shot.mask) gi.drawImage(shot.pic, p.x, p.y, W * p.k, H * p.k);
  if (stage === 2 && shot.mask) { gi.fillStyle = 'rgba(4,27,37,.72)'; gi.fillRect(0, 0, ci.width, ci.height); const c = tint(shot.mask, W, H, [255, 255, 255], 255), g = c.getContext('2d'); g.globalCompositeOperation = 'source-in'; g.drawImage(shot.pic, 0, 0); gi.drawImage(c, p.x, p.y, W * p.k, H * p.k); }
  if (stage >= 3 && shot.me?.bent) { const [a, b, c, d] = shot.me.span, l = Math.min(0, a), t = Math.min(0, b), v = Math.max(W, c), u = Math.max(H, d), k = (l < 0 || t < 0 || v > W || u > H ? .94 : 1) * Math.min(ci.width / (v - l), ci.height / (u - t)), x0 = (ci.width - k * (v + l)) / 2, y0 = (ci.height - k * (u + t)) / 2; const q = shot.me.solid; gi.imageSmoothingQuality = 'high'; gi.drawImage(q.c, x0 + q.at[0] * k, y0 + q.at[1] * k, q.c.width / q.k * k, q.c.height / q.k * k); } else if (stage >= 3 && shot.mask) gi.drawImage(tint(shot.mask, W, H, [156, 196, 193], 255), p.x, p.y, W * p.k, H * p.k);
  if (stage >= 4 && shot.z) bars(seen().z); else fit($('bars'));
  if (stage >= 5 && shot.z) { const o = place(co, W, H), now = seen(), f = now.f, on = $('over').getAttribute('aria-pressed') === 'true' && !shot.now, map = ([x, y]) => [o.x + (x - f.x) / f.s * o.k, o.y + (y - f.y) / f.s * o.k];
    $('c-out').textContent = shot.me && !on && !shot.now ? 'Standard body: drag it' : 'Rebuilt from 128 numbers'; if (shot.me && !on && !shot.now) return drawStandard(go, co, o);
    if (on) { go.drawImage(shot.pic, o.x, o.y, W * o.k, H * o.k); go.fillStyle = 'rgba(4,27,37,.45)'; go.fillRect(0, 0, co.width, co.height); }
    const [px, py] = map([0, 0]); go.globalAlpha = on ? .85 : 1; go.imageSmoothingQuality = 'high'; go.drawImage(picture(now.img), px, py, net.info.w / f.s * o.k, net.info.h / f.s * o.k); go.globalAlpha = 1;
    if ($('check').getAttribute('aria-pressed') === 'true') bones(go, shot.google.map(q => q && [o.x + q[0] * o.k, o.y + q[1] * o.k]), BLUE, co.width * .005);
    bones(go, (on ? shot.read : now.read).map(map), LIME, co.width * .006); } };
// 0: the person's own shape as the network read it, 1: the standard body
const drawStandard = (g, c, o) => { const m = shot.me, t = m.t, mix = (a, b) => a + (b - a) * t, own = m.u.map(([x, y]) => [m.root[0] + x, m.root[1] - y]), at = m.body.map(([x, y]) => [m.px + x * m.L, m.py - y * m.L]), map = ([x, y]) => [o.x + x * o.k, o.y + y * o.k];
  if (t < 1) { const p = at.map(([x, y], i) => [mix(own[i][0], x), mix(own[i][1], y)]); as({ body: p, shape: { limb: mix(m.own.limb, 1), torso: mix(m.own.torso, 1), head: mix(m.own.head, 1) } }, () => drawFigure(g, p, map, mix(m.L0, m.L) * o.k)); if (t < .3) { g.globalAlpha = 1 - t / .3; const f = shot.f, [px, py] = map([-f.x / f.s, -f.y / f.s]); g.drawImage(picture(shot.img), px, py, net.info.w / f.s * o.k, net.info.h / f.s * o.k); g.globalAlpha = 1; } return; }
  as(m, () => drawFigure(g, at, map, m.L * o.k)); if (m.read) bones(g, m.read.map(([x, y]) => map([m.px + x * m.L, m.py - y * m.L])), LIME, c.width * .006);
  for (const [x, y] of dots()) { g.beginPath(); g.arc(x, y, c.width * .017, 0, 7); g.fillStyle = '#FF7A63'; g.fill(); g.lineWidth = 2; g.strokeStyle = STAGE; g.stroke(); } };
const dots = () => { const o = place($('out'), shot.W, shot.H), m = shot.me; return HANDLES.map(h => [o.x + (m.px + m.body[h][0] * m.L) * o.k, o.y + (m.py - m.body[h][1] * m.L) * o.k]); };
const slim = async mine => { const m = shot.me, t0 = performance.now(), ms = matchMedia('(prefers-reduced-motion:reduce)').matches ? 1 : 1400; do { await new Promise(requestAnimationFrame); if (mine !== turn || !shot) return false; const q = Math.min(1, (performance.now() - t0) / ms); m.t = q * q * (3 - 2 * q); drawPhoto(); } while (m.t < 1); return true; };
const G = { 5: 11, 6: 13, 7: 15, 9: 12, 10: 14, 11: 16, 13: 23, 14: 25, 15: 27, 17: 24, 18: 26, 19: 28 };
// every bone: from, to, length on the standard body, thickness for bending the outline, limb or torso
const BONES = [[0,1,.1,.075,1],[1,2,.11,.075,1],[2,3,.085,.05,1],[3,4,.082,.06,1],[2,5,.1124,.05,1],[5,6,.168,.04,0],[6,7,.145,.032,0],[7,8,.07,.028,0],[2,9,.1124,.05,1],[9,10,.168,.04,0],[10,11,.145,.032,0],[11,12,.07,.028,0],[0,13,.0514,.065,1],[13,14,.245,.06,0],[14,15,.24,.045,0],[15,16,.06,.03,0],[0,17,.0514,.065,1],[17,18,.245,.06,0],[18,19,.24,.045,0],[19,20,.06,.03,0]];
const AVERAGE = { limb: 1, torso: 1, head: 1 };
// joints as read by the network: right, up and depth, in photo pixels from the pelvis
const readUp = (z, f) => { const y = net.joints(z); return Array.from({ length: 21 }, (_, i) => [(y[3 * i] - y[0]) / f.s, (y[1] - y[3 * i + 1]) / f.s, (y[3 * i + 2] - y[2]) / f.s]); };
// the standard body in the pose that was read: same directions, average bone lengths
const standard = u => { const p = [[0, 0]]; for (const [a, b, len] of BONES) { const v = u[b].map((q, k) => q - u[a][k]), n = Math.hypot(...v) || 1; p[b] = [p[a][0] + v[0] / n * len, p[a][1] + v[1] / n * len]; } return p; };
const box = p => { let x0 = 9, y0 = 9, x1 = -9, y1 = -9; for (const part of net.info.parts) rad(part).forEach((q, i) => { const [x, y] = p[ORDER.indexOf(part[i])]; x0 = Math.min(x0, x - q); x1 = Math.max(x1, x + q); y0 = Math.min(y0, y - q); y1 = Math.max(y1, y + q); }); return [x0, y0, x1, y1]; };
const movable = () => { const u = readUp(shot.z, shot.f), b = standard(u), [x0, y0, x1, y1] = as({ body: b, shape: AVERAGE }, () => box(b)), [X0, Y0, X1, Y1] = shot.box, L = Math.min((Y1 - Y0) / (y1 - y0), 1.15 * (X1 - X0) / (x1 - x0)), sh = net.shape(shot.z);
  const px = (X0 + X1) / 2 - L * (x0 + x1) / 2, py = Y1 + L * y0, len = (i, j) => Math.hypot(b[i][0] - b[j][0], b[i][1] - b[j][1]), ln = {};
  for (const [t, m, n] of [[5, 'upper', 'fore'], [9, 'upper', 'fore'], [13, 'thigh', 'shin'], [17, 'thigh', 'shin']]) ln[t] = [Math.max(len(t, t + 1), .7 * REST[m]), Math.max(len(t + 1, t + 2), .7 * REST[n])];
  const r = [Math.hypot(u[3][0], u[3][1]) / .295, ...BONES.filter(q => !q[4] && q[2] > .1).map(([i, j, q]) => Math.hypot(u[j][0] - u[i][0], u[j][1] - u[i][1]) / q)].sort((i, j) => i - j), L0 = r[Math.floor(r.length * .7)];
  return { body: b.map(q => [...q]), start: b, shape: AVERAGE, own: { limb: sh[0], torso: sh[1], head: sh[2] }, lens: ln, L, px, py, L0, u, root: [(net.joints(shot.z)[0] - shot.f.x) / shot.f.s, (net.joints(shot.z)[1] - shot.f.y) / shot.f.s] }; };
// where the person's joints really are in the photo, only used to bend their outline: limbs from MediaPipe, trunk fitted between them
const trueJoints = m => { const { mask, W, H } = shot, g = shot.bend || shot.google, sp = m.u.map(([x, y]) => [m.root[0] + x, m.root[1] - y]), mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], [h, k, H1, K1] = [mid(sp[13], sp[17]), mid(sp[5], sp[9]), mid(g[13], g[17]), mid(g[5], g[9])];
  const p = [k[0] - h[0], k[1] - h[1]], q = [K1[0] - H1[0], K1[1] - H1[1]], n = p[0] ** 2 + p[1] ** 2 || 1, c = (p[0] * q[0] + p[1] * q[1]) / n, t = (p[0] * q[1] - p[1] * q[0]) / n, fitted = ([x, y]) => [H1[0] + c * (x - h[0]) - t * (y - h[1]), H1[1] + t * (x - h[0]) + c * (y - h[1])];
  const o = sp.map((v, i) => g[i] || fitted(v)); for (const [e, w, z] of [[6, 7, 8], [10, 11, 12]]) { const d = Math.hypot(o[w][0] - o[e][0], o[w][1] - o[e][1]) || 1; if (!g[z]) o[z] = [o[w][0] + (o[w][0] - o[e][0]) / d * .07 * m.L0, o[w][1] + (o[w][1] - o[e][1]) / d * .07 * m.L0]; } for (const [a, z] of [[15, 16], [19, 20]]) if (!g[z]) o[z] = [o[a][0] + sp[z][0] - sp[a][0], o[a][1] + sp[z][1] - sp[a][1]];
  // the widest circle around each joint that stays inside the outline: how thick the person is there
  m.thick = o.map(([x, y], i) => { const b = BONES.find(q => q[1] === i) || BONES[0], usual = b[3] * m.L0 * (b[4] ? m.own.torso : m.own.limb), R = Math.ceil((shot.bend ? 2 : 1.4) * usual); let best = R; for (let v = -R; v <= R; v++) for (let u = -R; u <= R; u++) { const X = Math.round(x + u), Y = Math.round(y + v); if (X < 0 || Y < 0 || X >= W || Y >= H || !mask[Y * W + X]) best = Math.min(best, Math.hypot(u, v)); } return Math.max(best, .35 * usual); });
  m.oroot = o[0]; return o.map(([x, y]) => [x - o[0][0], o[0][1] - y]); };
// the person's own outline, cut into small tiles that each follow the nearest bones
const tiles = m => { m.o = trueJoints(m); const { W, H, mask } = shot, c = Math.max(2, Math.round(Math.max(W, H) / 160)), id = new Map(), pts = [], quads = [], at = (x, y) => { const k = y * 4096 + x; if (!id.has(k)) { id.set(k, pts.length); pts.push([x - m.oroot[0], m.oroot[1] - y]); } return id.get(k); };
  for (let y = 0; y < H; y += c) for (let x = 0; x < W; x += c) { let n = 0, t = 0; for (let j = y; j < Math.min(H, y + c); j++) for (let i = x; i < Math.min(W, x + c); i++) { t++; n += mask[j * W + i]; } if (2 * n >= t) quads.push([at(x, y), at(x + c, y), at(x + c, y + c), at(x, y + c)]); }
  const inside = (x, y, g) => { let v = false; for (let i = 0, j = g.length - 1; i < g.length; j = i++) if ((g[i][1] > y) !== (g[j][1] > y) && x < (g[j][0] - g[i][0]) * (y - g[i][1]) / (g[j][1] - g[i][1]) + g[i][0]) v = !v; return v; };
  const skin = pts.map(([x, y]) => { const own = shot.parts?.find(([, g]) => !g || inside(x + m.oroot[0], m.oroot[1] - y, g))?.[0], d = BONES.map(([a, b, , w, k]) => { const [p, q] = [m.o[a], m.o[b]], vx = q[0] - p[0], vy = q[1] - p[1], t = Math.max(0, Math.min(1, ((x - p[0]) * vx + (y - p[1]) * vy) / (vx * vx + vy * vy || 1))); return Math.hypot(x - p[0] - t * vx, y - p[1] - t * vy) / (w * m.L0 * (k ? m.own.torso : m.own.limb)); });
    if (own) d.forEach((_, i) => { if (!own.includes(i)) d[i] = 1e6; }); const n = d.indexOf(Math.min(...d)), out = []; let sum = 0; BONES.forEach(([a, b], i) => { if (i !== n && ![a, b].some(j => j === BONES[n][0] || j === BONES[n][1])) return; const w = Math.exp(-6 * (d[i] - d[n])); if (w > .02) { out.push([i, w]); sum += w; } }); return out.map(([i, w]) => [i, w / sum]); });
  return { pts, quads, skin, c }; };
// bend the outline: each bone turns as much as the visitor turned it. Where the network had misread a limb, that head start fades as the limb is moved
const bend = m => { const t = m.tiles ||= tiles(m), J = [[0, 0]], wrap = a => Math.atan2(Math.sin(a), Math.cos(a)), M = BONES.map(([a, b]) => { const v = p => [p[b][0] - p[a][0], p[b][1] - p[a][1]], [p, q, o] = [v(m.start), v(m.body), v(m.o)], A = u => Math.atan2(u[1], u[0]), turned = wrap(A(q) - A(p)), was = wrap(A(o) - A(p)), len = Math.hypot(...q) / (Math.hypot(...p) || 1), an = turned - was * (1 - Math.exp(-3 * Math.abs(turned))), c = len * Math.cos(an), s = len * Math.sin(an); J[b] = [J[a][0] + c * o[0] - s * o[1], J[a][1] + s * o[0] + c * o[1]]; return [c, s, a]; });
  m.joints = J.map(([x, y]) => [m.oroot[0] + x, m.oroot[1] - y]);
  return t.pts.map(([x, y], i) => { let X = 0, Y = 0; for (const [k, w] of t.skin[i]) { const [c, s, a] = M[k], u = x - m.o[a][0], v = y - m.o[a][1]; X += w * (J[a][0] + c * u - s * v); Y += w * (J[a][1] + s * u + c * v); } return [m.oroot[0] + X, m.oroot[1] - Y]; }); };
// overstretched tiles are left out; the limbs themselves, at the person's own thickness, close the gaps they leave
const whole = (pts, c) => shot.me.tiles.quads.filter(q => q.every((a, k) => { const b = q[(k + 1) % 4], d = q[(k + 2) % 4]; return Math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1]) < 2.2 * c && Math.hypot(pts[a][0] - pts[d][0], pts[a][1] - pts[d][1]) < 3 * c; }));
const flood = (on, W, H, want, visit) => { const lab = new Uint8Array(W * H); for (let i = 0; i < W * H; i++) { if (lab[i] || on[i] !== want) continue; const st = [i], all = []; lab[i] = 1; while (st.length) { const p = st.pop(), x = p % W; all.push(p); for (const q of [p - W, p + W, x ? p - 1 : -1, x < W - 1 ? p + 1 : -1]) if (q >= 0 && q < W * H && !lab[q] && on[q] === want) { lab[q] = 1; st.push(q); } } visit(all); } };
// one solid, smooth outline: blur, cut at the middle, keep the largest piece, close pinholes
const solid = m => { let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9; const grow = (x, y, q) => { x0 = Math.min(x0, x - q); x1 = Math.max(x1, x + q); y0 = Math.min(y0, y - q); y1 = Math.max(y1, y + q); }; for (const q of m.show) for (const i of q) grow(...m.bent[i], 0); m.joints.forEach(([x, y], i) => grow(x, y, m.thick[i]));
  const k = 300 / Math.max(x1 - x0, y1 - y0), e = 8, W = Math.ceil((x1 - x0) * k) + 2 * e, H = Math.ceil((y1 - y0) * k) + 2 * e, c = document.createElement('canvas'); c.width = W; c.height = H; const g = c.getContext('2d', { willReadFrequently: true }), map = ([x, y]) => [e + (x - x0) * k, e + (y - y0) * k];
  drawTiles(g, m.bent, map, '#fff'); for (const [a, b] of BONES) capsule(g, map(m.joints[a]), map(m.joints[b]), m.thick[a] * k * .97, m.thick[b] * k * .97); for (const [a, b] of [[5, 9], [13, 17]]) capsule(g, map(m.joints[a]), map(m.joints[b]), Math.min(m.thick[a], m.thick[b]) * k * .9, Math.min(m.thick[a], m.thick[b]) * k * .9);
  const d = g.getImageData(0, 0, W, H); let v = Float32Array.from({ length: W * H }, (_, i) => d.data[4 * i + 3] / 255); const R = 3; for (let n = 0; n < 2; n++) for (const [step, len, rows, jump] of [[1, W, H, W], [W, H, W, 1]]) { const w = new Float32Array(W * H); for (let j = 0; j < rows; j++) { let s = 0; const at = i => i < 0 || i >= len ? 0 : v[j * jump + i * step]; for (let i = -R; i < R; i++) s += at(i); for (let i = 0; i < len; i++) { s += at(i + R); w[j * jump + i * step] = s / (2 * R + 1); s -= at(i - R); } } v = w; }
  const on = Uint8Array.from(v, q => +(q > .45)); const parts = []; flood(on, W, H, 1, q => parts.push(q)); parts.sort((a, b) => b.length - a.length).slice(1).forEach(q => q.forEach(i => { v[i] = 0; })); flood(on, W, H, 0, q => { if (q.length < 70) q.forEach(i => { for (let y = -2; y <= 2; y++) for (let x = -2; x <= 2; x++) v[i + y * W + x] = 1; }); });
  let X0 = W, Y0 = H, X1 = 0, Y1 = 0; for (let i = 0; i < W * H; i++) { const q = Math.max(0, Math.min(1, (v[i] - .45) * 7)); d.data[4 * i] = 156; d.data[4 * i + 1] = 196; d.data[4 * i + 2] = 193; d.data[4 * i + 3] = 255 * q; if (v[i] > .5) { const x = i % W, y = (i - x) / W; X0 = Math.min(X0, x); X1 = Math.max(X1, x + 1); Y0 = Math.min(Y0, y); Y1 = Math.max(Y1, y + 1); } } g.putImageData(d, 0, 0);
  const back = (x, y) => [x0 + (x - e) / k, y0 + (y - e) / k]; m.solid = { c, k, at: back(0, 0) }; m.span = [...back(X0, Y0), ...back(X1, Y1)]; };
const drawTiles = (g, pts, map, color) => { g.fillStyle = g.strokeStyle = color; g.lineWidth = 1.6; g.lineJoin = 'round'; for (const q of shot.me.show) { g.beginPath(); q.forEach((i, k) => { const [x, y] = map(pts[i]); k ? g.lineTo(x, y) : g.moveTo(x, y); }); g.closePath(); g.fill(); g.stroke(); } };
// what the network makes of the bent outline, put on the standard body so it can be compared with the visitor's pose
const askNetwork = m => { m.bent = bend(m); m.show = whole(m.bent, m.tiles.c); solid(m); const f = frameOf(...m.span), { h, w } = net.info, q = m.solid; small.width = w; small.height = h; const g = small.getContext('2d', { willReadFrequently: true }); g.imageSmoothingQuality = 'high'; g.drawImage(q.c, f.x + f.s * q.at[0], f.y + f.s * q.at[1], q.c.width / q.k * f.s, q.c.height / q.k * f.s);
  const d = g.getImageData(0, 0, w, h).data, x = new Float32Array(h * w); for (let i = 0; i < h * w; i++) x[i] = d[4 * i + 3] > 127 ? 1 : 0; m.z = net.encode(x); m.read = standard(readUp(m.z, f)); m.miss = m.read.reduce((s, q, i) => s + Math.hypot(q[0] - m.body[i][0], q[1] - m.body[i][1]), 0) / 21 * 170; };
const drawFigure = (g, p, map, k) => { drawBody(g, p, map, k, '#8F3A2C'); drawBody(g, p, map, k * .84, '#F0B4A6'); };
const seen = () => shot.now || { z: shot.me?.z || shot.z, img: shot.img, read: shot.read, f: shot.f };
const press = (id, on) => $(id).setAttribute('aria-pressed', String(on));
const movePhotoBody = (h, to) => { const m = shot.me; as(m, () => pull(h, to)); askNetwork(m); $('back').disabled = false; $('say').textContent = `Green is what the network reads from the outline. Off by ${m.miss.toFixed(0)} cm.`; drawPhoto(); };
const editNumbers = (i, v) => { const o = seen(), z = Float32Array.from(o.z); z[i] = v; shot.now = { z, img: net.decode(z), read: readJoints(z), f: shot.f }; press('over', false); press('check', false); $('back').disabled = false; $('say').textContent = 'New numbers, new body.'; drawPhoto(); };
const fail = (lines, t) => { shot = null; oops = lines; step(0); $('back').disabled = $('over').disabled = $('check').disabled = true; $('c-in').textContent = 'Your photo'; $('say').textContent = t; $('say').classList.add('bad'); $('in').style.cursor = 'pointer'; drawPhoto(); };
let turn = 0, busy = false;
const usePhoto = async (file, made) => { // made: a cut-out prepared earlier with the same tool
  if (busy) { stopReader(); busy = false; } const mine = ++turn, say = t => { if (tab === 'photo') $('say').textContent = t; }; oops = null; $('say').classList.remove('bad'); $('in').style.cursor = ''; if (!made) $('stage').scrollIntoView({ block: 'nearest' });
  let bmp; try { bmp = await createImageBitmap(file, { imageOrientation: 'from-image' }); } catch { return fail(['This file type', 'does not open here'], /hei[cf]/i.test(file.name + file.type) ? 'This browser cannot open iPhone HEIC photos. Use a JPG, or a screenshot of the photo.' : 'This browser cannot open that file. Use a JPG or PNG.'); } $('over').disabled = $('check').disabled = true;
  try { // MediaPipe's mask reader crashes unless the width is a multiple of 4
    const k = Math.min(1, 640 / Math.max(bmp.width, bmp.height)), W = 4 * Math.max(1, Math.round(bmp.width * k / 4)), H = Math.max(1, Math.round(bmp.height * k)), pic = document.createElement('canvas'); pic.width = W; pic.height = H; pic.getContext('2d').drawImage(bmp, 0, 0, W, H);
    shot = { W, H, pic, sample: !!made, bend: made?.bend, parts: made?.parts }; // the example's bending joints are placed by hand, a drawing misleads MediaPipe
    $('back').disabled = true; $('over').setAttribute('aria-pressed', 'true'); step(1); drawPhoto(1); say(made ? 'Meet Santa.' : reader ? 'Finding the person…' : 'Loading, about 15 MB the first time…'); await wait(made ? 900 : 60); if (mine !== turn) return;
    let big, lm; if (made) { const m = new Uint8Array(W * H); let i = 0; made.runs.forEach((n, k) => { m.fill(k % 2, i, i += n); }); big = { m }; } else {
    busy = true; const r = await readPhoto(await createImageBitmap(pic), () => { if (mine === turn) say('Finding the person…'); }); if (mine !== turn) return; busy = false; lm = r.lm; if (!lm) return fail(['No person found'], 'No person found. Use a photo with the whole body in view.');
    const there = i => lm[i].visibility > .3 && lm[i].y < 1.02 && lm[i].y > -.02, low = there(25) || there(26);
    if (!low) return fail(['Step back:', 'whole body needed'], 'Only part of the body is in view. Use a photo that shows head to feet.');
    big = biggest(r.mask, W, H); if (big.n < 400) return fail(['Too far away'], 'The person is too small. Use a closer photo.'); }
    shot.mask = big.m; step(2); drawPhoto(2); say('Cut out.'); await wait(1100); if (mine !== turn || !shot) return;
    let x0 = W, y0 = H, x1 = 0, y1 = 0; for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (big.m[y * W + x]) { x0 = Math.min(x0, x); x1 = Math.max(x1, x + 1); y0 = Math.min(y0, y); y1 = Math.max(y1, y + 1); }
    shot.f = frameOf(x0, y0, x1, y1); shot.box = [x0, y0, x1, y1]; step(3); drawPhoto(3); say('This is all the network gets.'); await wait(1300); if (mine !== turn || !shot) return;
    const { h, w } = net.info, x = new Float32Array(h * w); for (let i = 0; i < h; i++) for (let j = 0; j < w; j++) { let s = 0, n = 0; for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) { const u = Math.floor((j + (a + .5) / 4 - shot.f.x) / shot.f.s), v = Math.floor((i + (b + .5) / 4 - shot.f.y) / shot.f.s); n++; if (u >= 0 && v >= 0 && u < W && v < H) s += big.m[v * W + u]; } x[i * w + j] = s * 2 >= n ? 1 : 0; }
    shot.z = net.encode(x); shot.img = net.decode(shot.z); shot.read = readJoints(shot.z); step(4); drawPhoto(4); say('Now it is 128 numbers.'); await wait(1100); if (mine !== turn || !shot) return;
    shot.google = made ? made.google : Array(21).fill(null); if (lm) for (const [a, b] of Object.entries(G)) shot.google[a] = [lm[b].x * W, lm[b].y * H];
    const feet = lm && (Math.min(lm[27].visibility, lm[28].visibility) < .4 || lm[27].y > 1 || lm[28].y > 1);
    step(5); drawPhoto(5); say('Rebuilt, in your shape.'.replace('your', made ? 'Santa’s' : 'your')); await wait(1500); if (mine !== turn || !shot) return;
    const me = movable(); me.t = 0; shot.me = me; press('over', false); say('Same pose, standard body.'); if (!await slim(mine)) return; step(6); $('over').disabled = $('check').disabled = false;
    say((feet ? 'Feet out of view, so the legs are a guess. ' : '') + (made ? 'Now drag the dots, and watch Santa’s outline.' : 'Now drag the dots, and watch your outline.')); $('out').style.touchAction = $('bars').style.touchAction = 'none';
  } catch (err) { console.error(err); if (mine === turn) busy = false, fail(['Something broke'], 'That did not work here: ' + String(err?.message || err).slice(0, 120)); } };
$('file').addEventListener('change', e => { if (e.target.files[0] && net) usePhoto(e.target.files[0]); e.target.value = ''; });
for (const id of ['over', 'check']) $(id).addEventListener('click', () => { const on = $(id).getAttribute('aria-pressed') !== 'true'; press(id, on); if (id === 'check' && on) press('over', true); if (id === 'over' && !on) press('check', false); if ($('over').getAttribute('aria-pressed') === 'true') shot.now = null; drawPhoto(); });

let grab = -1, paint = false; const spot = (c, e) => { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) * c.width / r.width, (e.clientY - r.top) * c.height / r.height]; };
const ready = () => tab === 'photo' && shot?.me?.t === 1;
$('out').addEventListener('pointerdown', e => { if (!ready() || shot.now || $('over').getAttribute('aria-pressed') === 'true') return; const [x, y] = spot($('out'), e); let b = $('out').width * .09; grab = -1; dots().forEach(([u, v], i) => { const d = Math.hypot(x - u, y - v); if (d < b) { b = d; grab = HANDLES[i]; } }); if (grab >= 0) $('out').setPointerCapture(e.pointerId); });
$('out').addEventListener('pointermove', e => { if (grab < 0 || !ready()) return; const [x, y] = spot($('out'), e), o = place($('out'), shot.W, shot.H); later(() => { const m = shot.me; if (grab >= 0) movePhotoBody(grab, [((x - o.x) / o.k - m.px) / m.L, (m.py - (y - o.y) / o.k) / m.L]); }); });
const setBar = e => { const c = $('bars'), [x, y] = spot(c, e), tall = c.height > c.width, i = Math.floor(tall ? y / c.height * 128 : x / c.width * 128), mid = (tall ? c.width : c.height) / 2, v = ((tall ? x : y) - mid) / mid / .92 * 3; if (i >= 0 && i < 128) later(() => editNumbers(i, Math.max(-3, Math.min(3, v)))); };
$('bars').addEventListener('pointerdown', e => { if (ready()) { paint = true; $('bars').setPointerCapture(e.pointerId); setBar(e); } }); $('bars').addEventListener('pointermove', e => { if (paint && ready()) setBar(e); });
for (const n of ['pointerup', 'pointercancel']) { $('out').addEventListener(n, () => { grab = -1; }); $('bars').addEventListener(n, () => { paint = false; }); }
$('back').onclick = () => { const { tiles: t, o, oroot, thick } = shot.me; shot.now = null; shot.me = Object.assign(movable(), { t: 1, tiles: t, o, oroot, thick }); $('back').disabled = true; press('over', false); $('say').textContent = 'Back to your pose.'; drawPhoto(); };

// ---------- tabs and start
const CAP = { pose: ['You pose it', 'The network redraws it'], photo: ['Your photo', 'Rebuilt from 128 numbers'] };
const redraw = () => net && ({ pose: drawPose, photo: () => drawPhoto() })[tab]();
const go = t => { tab = CAP[t] ? t : 'photo'; for (const k of Object.keys(CAP)) { $('t-' + k).setAttribute('aria-selected', k === tab); $('p-' + k).hidden = k !== tab; } $('pick').hidden = tab !== 'photo'; $('say').classList.remove('bad'); [$('c-in').textContent, $('c-out').textContent] = CAP[tab]; $('in').style.cursor = tab === 'pose' ? 'grab' : shot ? '' : 'pointer'; $('in').style.touchAction = tab === 'pose' ? 'none' : 'auto'; $('out').style.touchAction = $('bars').style.touchAction = tab === 'photo' && shot?.google ? 'none' : 'auto';
  if (tab === 'photo') $('say').textContent = shot ? (shot.sample ? 'Drag Santa’s dots.' : 'Your last photo.') : ''; redraw(); };
for (const k of Object.keys(CAP)) $('t-' + k).onclick = () => { history.replaceState(null, '', '#' + k); go(k); };
addEventListener('hashchange', () => go(location.hash.slice(1)));
(async () => { try { const [i, b] = await Promise.all([fetch('net.json').then(r => r.json()), bytes('weights.json')]); net = new PoseNet(i, b.buffer); }
  catch (err) { console.error(err); $('say').textContent = 'The network could not be loaded. Please reload the page.'; return; }
  body = make(POSES.Disco); go(location.hash.slice(1) || 'photo');
  if (tab === 'photo') try { const [g, m] = await Promise.all([fetch('sample.png').then(q => q.ok && q.blob()), fetch('sample.json').then(q => q.ok && q.json())]); if (g && m && !turn) usePhoto(g, m); } catch { /* no example: the empty panel invites a photo */ }
  const ro = new ResizeObserver(() => later(redraw)); ro.observe($('stage')); })();
window.demo = { usePhoto, get net() { return net; }, get shot() { return shot; }, get body() { return body; } };
}
