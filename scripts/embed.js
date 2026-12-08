// まだ特徴を計算していないカード画像だけダウンロードして特徴を計算する。
//   data/emb.bin   … Int8 の特徴ベクトルを並べたもの（1枚につき views 個、カードの順に）
//   data/emb.json  … { version, dim, views, ids: [ocha_product_id, ...] }（emb.bin と同じ順）
import fs from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import * as T from '@huggingface/transformers';
import { createExtractor, quantize, imageUrl, SIZE, FEATURE_VERSION, INDEX_VIEWS, selftestRgb } from '../app/lib/feature.js';

const DATA_DIR = process.env.DATA_DIR || 'data';
const UA = 'Mozilla/5.0 (compatible; card-price-lens/1.0)';
const CONCURRENCY = 4;

export async function loadRgb(buf) {
  return new Uint8Array(
    await sharp(buf).removeAlpha().resize(SIZE, SIZE, { fit: 'fill', kernel: 'cubic' }).raw().toBuffer(),
  );
}

// 店で撮ったときのように「小さく写って、少しぼけて、JPEG で荒れた」版を作る
// fx, fy があるときは、カードの左上の一部だけを切り出してから縮める
async function degrade(buf, { fx = 1, fy = 1, width, blur, quality }) {
  let img = sharp(buf).removeAlpha();
  if (fx < 1 || fy < 1) {
    // 切り出しと縮小を1回の処理で（途中で画像を保存しなおすと劣化して見本とずれる）
    const m = await sharp(buf).metadata();
    img = img.extract({ left: 0, top: 0, width: Math.round(m.width * fx), height: Math.round(m.height * fy) });
  }
  return img.resize(Math.max(20, Math.round(width * fx))).blur(blur).jpeg({ quality }).toBuffer();
}

async function download(url) {
  for (let attempt = 1; ; attempt++) {
    try {
      const res = await fetch(url, { headers: { 'User-Agent': UA } });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return Buffer.from(await res.arrayBuffer());
    } catch (e) {
      if (attempt >= 3) throw e;
      await new Promise((r) => setTimeout(r, 2000 * attempt));
    }
  }
}

async function main() {
  const { cards } = JSON.parse(await fs.readFile(path.join(DATA_DIR, 'cards.json'), 'utf8'));
  const views = INDEX_VIEWS.length;
  let meta = { version: FEATURE_VERSION, dim: 0, views, ids: [] };
  let vecs = [];
  try {
    const m = JSON.parse(await fs.readFile(path.join(DATA_DIR, 'emb.json'), 'utf8'));
    if (m.version === FEATURE_VERSION && m.views === views) {
      const buf = await fs.readFile(path.join(DATA_DIR, 'emb.bin'));
      const bin = new Int8Array(buf.buffer, buf.byteOffset, buf.length);
      const per = m.dim * views;
      meta = m;
      vecs = m.ids.map((_, k) => bin.slice(k * per, (k + 1) * per));
    } else console.log('特徴の作り方が変わったので全部計算し直す');
  } catch {}

  const have = new Set(meta.ids);
  const todo = [...new Set(cards.map((c) => c.i).filter((i) => i != null && !have.has(i)))];
  console.log(`特徴あり ${have.size} / 新しく計算 ${todo.length}`);
  if (!todo.length && meta.selftest) return;

  const extract = await createExtractor(T);
  const selftest = Array.from(quantize(await extract(selftestRgb())));
  let done = 0, failed = 0, clipped = 0;
  const queue = [...todo];
  async function worker() {
    while (queue.length) {
      const id = queue.shift();
      try {
        const img = await download(imageUrl(id));
        const parts = [];
        for (const view of INDEX_VIEWS) parts.push(quantize(await extract(await loadRgb(await degrade(img, view)))));
        const dim = parts[0].length;
        const q = new Int8Array(dim * views);
        parts.forEach((p, k) => q.set(p, k * dim));
        for (const x of q) if (x === 127 || x === -127) clipped++;
        meta.ids.push(id);
        vecs.push(q);
        meta.dim = dim;
      } catch (e) {
        failed++;
        console.warn(`画像 ${id} 失敗: ${e.message}`);
      }
      if (++done % 200 === 0) console.log(`${done}/${todo.length}`);
    }
  }
  await Promise.all(Array.from({ length: CONCURRENCY }, worker));

  // 今のカード一覧にない画像の特徴は捨てる（ファイルを大きくしない）
  const live = new Set(cards.map((c) => c.i));
  const keep = meta.ids.map((id, k) => [id, vecs[k]]).filter(([id]) => live.has(id));
  const per = meta.dim * views;
  const out = new Int8Array(keep.length * per);
  keep.forEach(([, v], k) => out.set(v, k * per));
  await fs.writeFile(path.join(DATA_DIR, 'emb.bin'), out);
  await fs.writeFile(
    path.join(DATA_DIR, 'emb.json'),
    JSON.stringify({ version: FEATURE_VERSION, dim: meta.dim, views, ids: keep.map(([id]) => id), selftest }),
  );
  console.log(`保存 ${keep.length} 件（失敗 ${failed}、はみ出し値 ${clipped}）`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
