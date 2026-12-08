// 実物の写真で通しテスト：カード検出AI → 見えている範囲 → 照らし合わせ。結果を絵にして保存する
//   node scripts/eval-real.js 写真.jpg 検出モデル.onnx 出力.png
import fs from 'node:fs/promises';
import sharp from 'sharp';
import * as ort from 'onnxruntime-node';
import * as T from '@huggingface/transformers';
import { createExtractor, SIZE, PCA_PATH, PATCH_PATH } from '../app/lib/feature.js';
import { makeIndex } from '../app/lib/match.js';
import { DET_SIZE, decodeYolo, detectCards, visibleRegions, analyzeCards } from '../app/lib/pipeline.js';

const [photo, modelPath, outPath] = process.argv.slice(2);
const meta = await sharp(photo).metadata();
const W = meta.width, H = meta.height;
const sess = await ort.InferenceSession.create(modelPath);
async function runTile(sx, sy, sw, sh) {
  const scale = Math.min(DET_SIZE / sw, DET_SIZE / sh);
  const nw = Math.round(sw * scale), nh = Math.round(sh * scale);
  const padX = Math.floor((DET_SIZE - nw) / 2), padY = Math.floor((DET_SIZE - nh) / 2);
  const lb = await sharp(photo).extract({ left: sx, top: sy, width: Math.min(sw, W - sx), height: Math.min(sh, H - sy) }).resize(nw, nh, { fit: 'fill' })
    .extend({ top: padY, bottom: DET_SIZE - nh - padY, left: padX, right: DET_SIZE - nw - padX, background: '#727272' }).removeAlpha().raw().toBuffer();
  const x = new Float32Array(3 * DET_SIZE * DET_SIZE);
  for (let i = 0; i < DET_SIZE * DET_SIZE; i++) for (let c = 0; c < 3; c++) x[c * DET_SIZE * DET_SIZE + i] = lb[i * 3 + c] / 255;
  const res = await sess.run({ [sess.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, DET_SIZE, DET_SIZE]) });
  const o = res[sess.outputNames[0]];
  return decodeYolo(o.data, o.dims[2], { scale, padX, padY }, { conf: +(process.env.CONF || 0.3), iou: +(process.env.IOU || 0.7) })
    .map((b) => ({ ...b, x1: b.x1 + sx, x2: b.x2 + sx, y1: b.y1 + sy, y2: b.y2 + sy }));
}
let t = Date.now();
const boxes = process.env.NOTILE ? await runTile(0, 0, W, H) : await detectCards(runTile, W, H);
console.log(`検出 ${boxes.length} 枚（${Date.now() - t}ms）`);

const regions = visibleRegions(boxes, W, H);
const m = JSON.parse(await fs.readFile('data/emb.json', 'utf8'));
const b = await fs.readFile('data/emb.bin');
const pbin = process.env.NOPATCH ? null : await fs.readFile('data/patch.bin').catch(() => null);
const idx = makeIndex(m, b, pbin);
const f32 = (x) => new Float32Array(x.buffer.slice(x.byteOffset, x.byteOffset + x.length));
const pb = await fs.readFile(`app/${PCA_PATH}`);
const pp = await fs.readFile(`app/${PATCH_PATH}`).catch(() => null);
const ex = await createExtractor(T, {}, f32(pb), pp && f32(pp));
if (!idx.patch) console.log('（細かい見くらべなし）');
const full = sharp(photo);
const env = {
  crop: () => null,
  extract: async (p) => ex(await p),
};
env.crop = (x1, y1, x2, y2) => {
  const left = Math.max(0, Math.round(x1)), top = Math.max(0, Math.round(y1));
  const width = Math.min(W - left, Math.round(x2 - x1)), height = Math.min(H - top, Math.round(y2 - y1));
  return full.clone().extract({ left, top, width, height }).resize(SIZE, SIZE, { fit: 'fill', kernel: 'cubic' }).removeAlpha().raw().toBuffer().then((d) => new Uint8Array(d));
};
t = Date.now();
const cards = await analyzeCards(regions, idx, env);
console.log(`判定（${Date.now() - t}ms）`);
const all = JSON.parse(await fs.readFile('data/cards.json', 'utf8')).cards;
const byImg = new Map(all.map((c) => [c.i, c]));
let svg = '';
cards.forEach((c, k) => {
  const top = c.root != null ? cards[c.root] : c;
  const card = top.matches ? byImg.get(top.matches[0].img) : null;
  const col = c.root != null ? '#39f' : c.sim >= 0.8 ? '#3f3' : c.sim >= 0.7 ? '#fc0' : '#f33';
  svg += `<rect x="${c.vis.x1}" y="${c.vis.y1}" width="${c.vis.x2 - c.vis.x1}" height="${c.vis.y2 - c.vis.y1}" fill="none" stroke="${col}" stroke-width="2"/>`;
  svg += `<text x="${c.vis.x1 + 2}" y="${c.vis.y1 + 12}" font-size="11" fill="#fff" stroke="#000" stroke-width="0.6" font-weight="bold">${k + 1}</text>`;
  console.log(String(k + 1).padStart(2), `fx=${c.fx.toFixed(2)} fy=${c.fy.toFixed(2)}`, c.root != null ? `→${c.root + 1}と同じ(${c.stripSim.toFixed(2)})` : `${(c.sim ?? 0).toFixed(2)}`, card ? `${card.n} ${card.m} ${card.r}` : '-');
});
await sharp(photo).composite([{ input: Buffer.from(`<svg width="${W}" height="${H}">${svg}</svg>`) }]).toFile(outPath);

// 見比べ用：写真の見えている部分｜一致したカードの同じ部分（環境変数 MONTAGE と IMGDIR があるとき）
if (process.env.MONTAGE && process.env.IMGDIR) {
  const TH = 110, cols = 6, cellW = 2 * 80 + 40, cellH = TH + 4;
  const tiles = [];
  for (const [k, c] of cards.entries()) {
    const top = c.root != null ? cards[c.root] : c;
    const card = top.matches ? byImg.get(top.matches[0].img) : null;
    const v = c.vis, w = Math.max(4, Math.round(v.x2 - v.x1)), h = Math.max(4, Math.round(v.y2 - v.y1));
    const a = await sharp(photo).extract({ left: Math.max(0, Math.round(v.x1)), top: Math.max(0, Math.round(v.y1)), width: Math.min(W - Math.round(v.x1), w), height: Math.min(H - Math.round(v.y1), h) }).resize({ height: TH, width: 80, fit: 'contain', background: '#222' }).png().toBuffer();
    let bimg = await sharp({ create: { width: 80, height: TH, channels: 3, background: '#400' } }).png().toBuffer();
    if (card) {
      try {
        const src = sharp(`${process.env.IMGDIR}/${card.i}.webp`); const md = await src.metadata();
        const cw = Math.max(4, Math.round(md.width * c.fx)), ch = Math.max(4, Math.round(md.height * c.fy));
        bimg = await sharp(`${process.env.IMGDIR}/${card.i}.webp`).extract({ left: 0, top: 0, width: cw, height: ch }).resize({ height: TH, width: 80, fit: 'contain', background: '#222' }).png().toBuffer();
      } catch {}
    }
    const x = (k % cols) * cellW, y = Math.floor(k / cols) * cellH;
    tiles.push({ input: a, left: x + 22, top: y }, { input: bimg, left: x + 104, top: y },
      { input: Buffer.from(`<svg width="22" height="20"><text x="1" y="14" font-size="13" fill="#fff">${k + 1}</text></svg>`), left: x, top: y });
  }
  await sharp({ create: { width: cols * cellW, height: Math.ceil(cards.length / cols) * cellH, channels: 3, background: '#111' } }).composite(tiles).png().toFile(process.env.MONTAGE);
}

// 検出した範囲を保存（環境変数 DUMP があるとき）
if (process.env.DUMP) {
  await fs.writeFile(process.env.DUMP, JSON.stringify(cards.map((c, k) => {
    const top = c.root != null ? cards[c.root] : c; const card = top.matches ? byImg.get(top.matches[0].img) : null;
    return { k: k + 1, score: +c.score.toFixed(3), strip: c.stripSim != null ? +c.stripSim.toFixed(3) : (c.coverRight ? "cov" : null), box: [c.vis.x1, c.vis.y1, c.vis.x2, c.vis.y2].map(Math.round), fx: +c.fx.toFixed(3), fy: +c.fy.toFixed(3), guess: card?.n ?? null, img: card?.i ?? null, sim: +(top.sim ?? 0).toFixed(3) };
  })));
}

// 切り出した部分の符号を保存（環境変数 DUMPQ があるとき。ハブ補正の調整用）
if (process.env.DUMPQ) {
  const ok = cards.filter((c) => c.q);
  const buf = new Uint8Array(ok.length * ok[0].q.code.length);
  ok.forEach((c, i) => buf.set(c.q.code, i * c.q.code.length));
  await fs.writeFile(process.env.DUMPQ + '.bin', buf);
  await fs.writeFile(process.env.DUMPQ + '.json', JSON.stringify(ok.map((c) => ({ views: c.views, img: c.matches?.[0]?.img, k: cards.indexOf(c) + 1 }))));
}

// 答え合わせページ用（環境変数 LABEL=出力フォルダ と LABELID=写真の名前）：見えている部分の切り抜きと候補
if (process.env.LABEL) {
  const dir = process.env.LABEL, pid = process.env.LABELID || 'p';
  await fs.mkdir(dir, { recursive: true });
  const out = [];
  for (const [k, c] of cards.entries()) {
    if (c.root != null || !c.matches) continue;
    const v = c.vis, pad = 0.08 * (v.x2 - v.x1);
    const left = Math.max(0, Math.round(v.x1 - pad)), top = Math.max(0, Math.round(v.y1 - pad));
    const width = Math.min(W - left, Math.round(v.x2 - v.x1 + 2 * pad)), height = Math.min(H - top, Math.round(v.y2 - v.y1 + 2 * pad));
    const name = `${pid}-${k + 1}.jpg`;
    await sharp(photo).extract({ left, top, width, height }).resize({ height: 300, width: 300, fit: 'inside' }).jpeg({ quality: 82 }).toFile(`${dir}/${name}`);
    const cands = [...new Set(c.matches.map((m) => m.img))].slice(0, 8);
    out.push({ id: `${pid}-${k + 1}`, crop: name, cands, sim: +c.sim.toFixed(3) });
  }
  await fs.writeFile(`${dir}/${pid}.json`, JSON.stringify(out));
  console.log(`答え合わせ用 ${out.length} 枚`);
}

// 順位を調べる用（環境変数 RANKS=出力.json）：各カードの候補を上位300まで
if (process.env.RANKS) {
  const { topMatches } = await import('../app/lib/match.js');
  const out = [];
  for (const [k, c] of cards.entries()) {
    if (c.root != null || !c.q) continue;
    const r = topMatches(idx, c.q.code, c.views, 300);
    out.push({ rr: c.matches.map((m) => [m.img, +(m.score ?? m.sim).toFixed(4)]), k: k + 1, fx: c.fx, fy: c.fy, box: [c.x1, c.y1, c.x2, c.y2], vis: c.vis, views: c.views, code: Buffer.from(c.q.code).toString('base64'), r: r.map((m) => [m.img, +m.sim.toFixed(4)]) });
  }
  await fs.writeFile(process.env.RANKS, JSON.stringify(out));
}
