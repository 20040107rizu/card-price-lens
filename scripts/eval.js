// 認識精度のテスト：カード画像を「ショーケース越しに撮った」ように崩して検索し、当たる率を見る
import fs from 'node:fs/promises';
import sharp from 'sharp';
import * as T from '@huggingface/transformers';
import { createExtractor, imageUrl, SIZE } from '../app/lib/feature.js';

const N = +(process.env.N || 150);
const { cards } = JSON.parse(await fs.readFile('data/cards.json', 'utf8'));
const meta = JSON.parse(await fs.readFile('data/emb.json', 'utf8'));
const bin = new Int8Array((await fs.readFile('data/emb.bin')).buffer.slice(0));
const byImg = new Map(cards.map((c) => [c.i, c]));
const extract = await createExtractor(T);

let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
const sample = [...meta.ids].sort(() => rnd() - 0.5).slice(0, N);

async function distort(buf, level) {
  const w = level === 'hard' ? 70 + rnd() * 40 : 120 + rnd() * 60; // 写真の中でのカードの幅(px)
  const ang = (rnd() - 0.5) * (level === 'hard' ? 14 : 6);
  let img = sharp(buf).removeAlpha().rotate(ang, { background: { r: 30, g: 30, b: 35 } })
    .resize(Math.round(w)).modulate({ brightness: 0.8 + rnd() * 0.4, saturation: 0.8 + rnd() * 0.3 })
    .blur(0.3 + rnd() * (level === 'hard' ? 1.2 : 0.5));
  const meta = await img.toBuffer({ resolveWithObject: true });
  const W = meta.info.width, H = meta.info.height;
  // 反射（白いななめの帯）
  const gx = Math.round(rnd() * W), op = level === 'hard' ? 0.45 : 0.25;
  const glare = Buffer.from(`<svg width="${W}" height="${H}"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff" stop-opacity="0"/><stop offset="0.5" stop-color="#fff" stop-opacity="${op}"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient></defs><rect x="${gx - W / 3}" y="0" width="${W / 1.5}" height="${H}" fill="url(#g)"/></svg>`);
  img = sharp(meta.data).composite([{ input: glare }]);
  // 雑な囲み：上下左右に背景を少し足す／少し切る
  const pad = () => Math.round((rnd() * 0.16 - 0.04) * W);
  const [t, b, l, r] = [pad(), pad(), pad(), pad()];
  let buf2 = await img.extend({ top: Math.max(0, t), bottom: Math.max(0, b), left: Math.max(0, l), right: Math.max(0, r), background: { r: 40, g: 35, b: 30 } }).jpeg({ quality: 55 }).toBuffer();
  const m2 = await sharp(buf2).metadata();
  const ct = Math.max(0, -t), cb = Math.max(0, -b), cl = Math.max(0, -l), cr = Math.max(0, -r);
  buf2 = await sharp(buf2).extract({ left: cl, top: ct, width: m2.width - cl - cr, height: m2.height - ct - cb }).toBuffer();
  return new Uint8Array(await sharp(buf2).resize(SIZE, SIZE, { fit: 'fill', kernel: 'cubic' }).raw().toBuffer());
}

function search(v) {
  const D = meta.dim, V = meta.views || 1, s = new Float32Array(meta.ids.length);
  for (let k = 0; k < meta.ids.length; k++) {
    let best = -1e9;
    for (let w = 0; w < V; w++) { let d = 0; const o = (k * V + w) * D; for (let j = 0; j < D; j++) d += bin[o + j] * v[j]; if (d > best) best = d; }
    s[k] = best;
  }
  return [...s.keys()].sort((a, b) => s[b] - s[a]).slice(0, 5).map((k) => meta.ids[k]);
}

for (const level of ['normal', 'hard']) {
  let top1 = 0, top5 = 0, same1 = 0;
  for (const id of sample) {
    const buf = Buffer.from(await (await fetch(imageUrl(id))).arrayBuffer());
    const top = search(await extract(await distort(buf, level)));
    if (top[0] === id) top1++;
    if (top.includes(id)) top5++;
    if (byImg.get(top[0])?.m === byImg.get(id)?.m) same1++;
  }
  console.log(`${level}: 1位で正解 ${(top1 / N * 100).toFixed(0)}% / 5位以内 ${(top5 / N * 100).toFixed(0)}% / 1位が同じカード番号 ${(same1 / N * 100).toFixed(0)}%`);
}
