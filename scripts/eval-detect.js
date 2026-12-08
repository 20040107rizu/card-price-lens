// 自動検出のテスト：写真から全カードを見つけて判定し、正解と比べる
//   node scripts/eval-detect.js 写真.jpg 正解.json
import fs from 'node:fs/promises';
import sharp from 'sharp';
import cvModule from '@techstark/opencv-js';
import * as T from '@huggingface/transformers';
import { createExtractor, SIZE } from '../app/lib/feature.js';
import { findCardQuads, warpQuad, pickDetections, cvReady } from '../app/lib/detect.js';
import { topMatches } from '../app/lib/match.js';

const [photo, truthFile] = process.argv.slice(2);
const { cv } = await cvReady(cvModule);
const { data, info } = await sharp(photo).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
const rgba = { data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.length), width: info.width, height: info.height };

let t = Date.now();
const cands = findCardQuads(cv, rgba);
console.log(`候補 ${cands.length} 個（${Date.now() - t}ms）`);

const meta = JSON.parse(await fs.readFile('data/emb.json', 'utf8'));
const buf = await fs.readFile('data/emb.bin');
const idx = { ...meta, vec: new Int8Array(buf.buffer, buf.byteOffset, buf.length) };
const extract = await createExtractor(T);
const src = cv.matFromImageData(rgba);
t = Date.now();
const scored = [];
for (const c of cands) {
  const rots = c.landscape ? [90, 270] : [0];
  let best = null;
  for (const r of rots) {
    const m = topMatches(idx, await extract(warpQuad(cv, src, c.quad, SIZE, r)), 3)[0];
    if (!best || m.sim > best.sim) best = { ...c, ...m, rot: r };
  }
  scored.push(best);
}
src.delete();
console.log(`判定 ${scored.length} 個（${Date.now() - t}ms）`);
const dets = pickDetections(scored);

const truth = JSON.parse(await fs.readFile(truthFile, 'utf8'));
const cards = JSON.parse(await fs.readFile('data/cards.json', 'utf8')).cards;
const byImg = new Map(cards.map((c) => [c.i, c]));
let found = 0, right = 0;
for (const tr of truth) {
  const d = dets.find((d) => tr.cx > d.box.x && tr.cx < d.box.x + d.box.w && tr.cy > d.box.y && tr.cy < d.box.y + d.box.h);
  if (!d) { console.log('見落とし', tr.id, byImg.get(tr.id)?.n); continue; }
  found++;
  const same = d.img === tr.id || (byImg.get(d.img)?.m === byImg.get(tr.id)?.m && byImg.get(d.img)?.n === byImg.get(tr.id)?.n);
  if (same) right++;
  else console.log('まちがい', tr.id, byImg.get(tr.id)?.n, '→', d.img, byImg.get(d.img)?.n, d.sim.toFixed(3));
}
const extra = dets.filter((d) => !truth.some((tr) => tr.cx > d.box.x && tr.cx < d.box.x + d.box.w && tr.cy > d.box.y && tr.cy < d.box.y + d.box.h));
for (const e of extra) console.log('よけいな検出', e.img, byImg.get(e.img)?.n, e.sim.toFixed(3), JSON.stringify(e.box));
console.log(`カード ${truth.length} 枚 → 見つけた ${found} / 正しく判定 ${right} / よけいな検出 ${extra.length}`);
const sims = scored.map((s) => s.sim).sort((a, b) => b - a);
console.log('似ている度（全部）', sims.map((s) => s.toFixed(2)).join(' '));
