// Make the opening example (web/sample.png, web/sample.json) from art/santa.svg. Needs Playwright: node demo/make_sample.cjs
const { chromium } = require('playwright'), fs = require('fs'), path = require('path');
const K = 2, scale = p => p && p.map(v => v * K);
const bend = Array(21).fill(null); // joints in drawing units, placed by hand; only used to bend the outline
Object.assign(bend, { 0: [134, 108], 3: [134, 54], 4: [134, 31], 5: [160, 64], 6: [186, 85], 7: [173, 96], 8: [165, 103], 9: [109, 65], 10: [88, 64], 11: [70, 49], 12: [54, 43], 13: [148, 112], 14: [154, 150], 15: [159, 187], 16: [176, 196], 17: [120, 112], 18: [115, 150], 19: [111, 187], 20: [94, 196] });
const parts = [ // body parts, each with the bones it may follow (positions in BONES of app.js)
  [[5, 6, 7], [[159, 54], [174, 51], [199, 84], [191, 99], [179, 106], [174, 114], [154, 114], [156, 98], [166, 90], [165, 74]]],
  [[9, 10, 11], [[0, 18], [77, 18], [112, 54], [103, 79], [0, 79]]],
  [[13, 14, 15], [[135, 114], [205, 114], [205, 210], [135, 210]]], [[17, 18, 19], [[75, 114], [135, 114], [135, 210], [75, 210]]],
  [[2, 3], [[104, -7], [174, -7], [174, 39], [155, 49], [112, 49]]], [[0, 1, 2, 4, 8, 12, 16], null]];
(async () => {
  const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 240 * K, height: 210 * K } }), svg = fs.readFileSync(path.join(__dirname, 'art/santa.svg'), 'utf8'), web = path.join(__dirname, 'web');
  const show = s => p.setContent('<style>body{margin:0;background:transparent}svg{display:block;width:100vw;height:100vh}</style>' + s);
  await show(svg); await p.screenshot({ path: path.join(web, 'sample.png') });
  await show(svg.replace(/<rect width="240"[^>]*>/, '')); const cut = (await p.screenshot({ omitBackground: true })).toString('base64');
  const runs = await p.evaluate(async d => { const i = new Image(); i.src = 'data:image/png;base64,' + d; await i.decode(); const c = document.createElement('canvas'); c.width = i.width; c.height = i.height; const g = c.getContext('2d'); g.drawImage(i, 0, 0); const a = g.getImageData(0, 0, c.width, c.height).data, out = []; let v = 0, n = 0; for (let k = 3; k < a.length; k += 4) { const m = +(a[k] > 127); if (m !== v) { out.push(n); n = 0; v = m; } n++; } out.push(n); return out; }, cut);
  fs.writeFileSync(path.join(web, 'sample.json'), JSON.stringify({ W: 240 * K, H: 210 * K, runs, bend: bend.map(scale), parts: parts.map(([q, g]) => [q, g && g.map(scale)]) })); await b.close();
})();
