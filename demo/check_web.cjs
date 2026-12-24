// Compare the browser network with PyTorch on the exported examples: node demo/check_web.cjs RUN_DIR
const fs = require('fs'), path = require('path'), { PoseNet } = require('./web/net.js');
const web = path.join(__dirname, 'web'), b = Uint8Array.from(Buffer.from(JSON.parse(fs.readFileSync(web + '/weights.json')), 'base64'));
const net = new PoseNet(JSON.parse(fs.readFileSync(web + '/net.json')), b.buffer);
const ex = JSON.parse(fs.readFileSync(path.join(process.argv[2], 'example.json')));
const gap = (a, c) => Math.max(...c.map((v, i) => Math.abs(v - a[i])));
let bad = 0;
ex.x.forEach((x, i) => {
  const mu = net.encode(Float32Array.from(x)), img = net.decode(mu), y = net.joints(mu);
  const g = [gap(mu, ex.mu[i]), gap(img, ex.img[i]), gap(y, ex.y[i].slice(0, 63))];
  console.log('largest gap: code', g[0].toFixed(4), 'image', g[1].toFixed(4), 'joints px', g[2].toFixed(4));
  if (g[0] > 0.05 || g[1] > 0.02 || g[2] > 0.1) bad = 1;
});
const m = Float32Array.from(ex.mu[0]); let t = performance.now(); for (let i = 0; i < 20; i++) net.decode(m);
const d = (performance.now() - t) / 20; t = performance.now(); for (let i = 0; i < 20; i++) net.encode(Float32Array.from(ex.x[0]));
console.log('decode ms', d.toFixed(1), 'encode ms', ((performance.now() - t) / 20).toFixed(1));
let a = 0, c = 0; for (let i = 0; i < 100; i++) { a += net.valid(net.decode(net.plain())); c += net.valid(net.decode(net.learned())); }
console.log('valid of 100: plain', a, 'learned', c);
process.exit(bad);
