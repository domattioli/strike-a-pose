// The demo network in plain JavaScript, no library. Works in a page, in a worker and in Node.
// Same layers as demo/train_demo.py, with batch norm folded into the weights by demo/export_web.py.
class PoseNet {
  constructor(info, buffer) {
    this.info = info; this.t = {};
    const u = new Uint16Array(buffer), all = new Float32Array(u.length);
    for (let i = 0; i < u.length; i++) {
      const h = u[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      all[i] = e === 0 ? s * f * 2 ** -24 : s * (1 + f / 1024) * 2 ** (e - 15);
    }
    for (const [k, [shape, off]] of Object.entries(info.tensors))
      this.t[k] = { shape, d: all.subarray(off, off + shape.reduce((a, b) => a * b, 1)) };
  }
  linear(k, x) {
    const [o, n] = this.t[k + 'w'].shape, w = this.t[k + 'w'].d, b = this.t[k + 'b'].d, y = new Float32Array(o);
    for (let i = 0; i < o; i++) { let s = b[i]; const q = i * n; for (let j = 0; j < n; j++) s += w[q + j] * x[j]; y[i] = s; }
    return y;
  }
  // 3x3 convolution, stride 2, padding 1; the input gets a one-pixel zero border first
  down(k, x, H, W) {
    const [O, I] = this.t[k + 'w'].shape, w = this.t[k + 'w'].d, b = this.t[k + 'b'].d;
    const h = H >> 1, v = W >> 1, P = W + 2, y = new Float32Array(O * h * v), p = new Float32Array(I * P * (H + 2));
    for (let i = 0; i < I; i++) for (let r = 0; r < H; r++) p.set(x.subarray((i * H + r) * W, (i * H + r + 1) * W), i * P * (H + 2) + (r + 1) * P + 1);
    for (let o = 0; o < O; o++) {
      const at = o * h * v;
      for (let i = 0; i < I; i++) {
        const q = (o * I + i) * 9, a = w[q], c = w[q + 1], d = w[q + 2], e = w[q + 3], f = w[q + 4], g = w[q + 5], l = w[q + 6], m = w[q + 7], n = w[q + 8];
        for (let r = 0; r < h; r++) {
          let s = i * P * (H + 2) + 2 * r * P, z = at + r * v;
          for (let j = 0; j < v; j++, s += 2, z++)
            y[z] += a * p[s] + c * p[s + 1] + d * p[s + 2] + e * p[s + P] + f * p[s + P + 1] + g * p[s + P + 2] + l * p[s + 2 * P] + m * p[s + 2 * P + 1] + n * p[s + 2 * P + 2];
        }
      }
      for (let z = at; z < at + h * v; z++) { const s = y[z] + b[o]; y[z] = s > 0 ? s : 0.2 * s; }
    }
    return y;
  }
  // 4x4 transposed convolution, stride 2, padding 1
  grow(k, x, H, W, last) {
    const [I, O] = this.t[k + 'w'].shape, w = this.t[k + 'w'].d, b = this.t[k + 'b'].d;
    const h = 2 * H, v = 2 * W, P = v + 2, y = new Float32Array(O * h * v), p = new Float32Array(P * (h + 2));
    for (let o = 0; o < O; o++) {
      p.fill(0);
      for (let i = 0; i < I; i++) {
        const q = (i * O + o) * 16;
        for (let r = 0; r < H; r++) for (let c = 0; c < 4; c++) {
          const a = w[q + c * 4], d = w[q + c * 4 + 1], e = w[q + c * 4 + 2], f = w[q + c * 4 + 3];
          let s = (2 * r + c) * P, z = (i * H + r) * W;
          for (let j = 0; j < W; j++, s += 2, z++) { const g = x[z]; p[s] += a * g; p[s + 1] += d * g; p[s + 2] += e * g; p[s + 3] += f * g; }
        }
      }
      for (let r = 0; r < h; r++) for (let j = 0; j < v; j++) {
        const s = p[(r + 1) * P + j + 1] + b[o];
        y[(o * h + r) * v + j] = last ? 1 / (1 + Math.exp(-s)) : s > 0 ? s : 0.2 * s;
      }
    }
    return y;
  }
  encode(x) {
    let { h, w } = this.info;
    for (let i = 0; i < 5; i++) { x = this.down('e' + i, x, h, w); h >>= 1; w >>= 1; }
    return this.linear('mu', x);
  }
  decode(z) {
    let x = this.linear('up', z), h = this.info.h >> 5, w = this.info.w >> 5;
    for (let i = 0; i < 5; i++) { x = this.grow('d' + i, x, h, w, i === 4); h *= 2; w *= 2; }
    return x;
  }
  // joints in picture pixels: 21 rows of x, y, depth
  joints(z) { return this.read(z).subarray(0, 63); }
  // limb, torso, head thickness and hip width, 1 is average
  shape(z) { return this.read(z).subarray(63, 67); }
  read(z) {
    const relu = a => a.map(v => Math.max(0, v));
    const y = this.linear('h2', relu(this.linear('h1', relu(this.linear('h0', z)))));
    return y.map((v, i) => v * this.t.sd.d[i] + this.t.mean.d[i]);
  }
  gauss(rnd = Math.random) { return Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd()); }
  plain() { return Float32Array.from({ length: 128 }, () => this.gauss()); }
  learned() {
    const w = this.t.gw.d; let u = Math.random(), k = 0;
    while (k < w.length - 1 && (u -= w[k]) > 0) k++;
    const e = this.plain(), y = new Float32Array(128), L = this.t.gl.d, m = this.t.gm.d;
    for (let i = 0; i < 128; i++) { let s = m[k * 128 + i]; for (let j = 0; j <= i; j++) s += L[(k * 128 + i) * 128 + j] * e[j]; y[i] = s; }
    return y;
  }
  // the outline check: a plausible size, in one piece (95 % of the body in the largest part)
  valid(img, cut = 0.15) {
    const { h, w, area } = this.info, seen = new Uint8Array(h * w); let total = 0, best = 0;
    for (let i = 0; i < h * w; i++) {
      if (img[i] <= cut) continue;
      total++; if (seen[i]) continue;
      const st = [i]; seen[i] = 1; let n = 0;
      while (st.length) {
        const p = st.pop(), r = (p / w) | 0, c = p % w; n++;
        for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) {
          const y = r + a, x = c + b, q = y * w + x;
          if (y >= 0 && y < h && x >= 0 && x < w && !seen[q] && img[q] > cut) { seen[q] = 1; st.push(q); }
        }
      }
      best = Math.max(best, n);
    }
    return total >= area[0] && total <= area[1] && best >= 0.95 * total;
  }
}
if (typeof module !== 'undefined') module.exports = { PoseNet };
