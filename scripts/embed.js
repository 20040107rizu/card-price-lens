// まだ特徴を計算していないカード画像だけダウンロードして特徴を計算する。
//   data/emb.bin   … 符号（1つの版あたり CODE_BYTES バイト）を並べたもの（1枚につき views 個、カードの順に）
//   data/emb.json  … { version, bytes, views, ids: [ocha_product_id, ...], selftest, adj, patchVersion, binv }（emb.bin と同じ順）
//   data/patch.bin … 細かい見くらべ用のパッチの符号（1枚 PATCH_BYTES、ids と同じ順。カード全体の版から作る）
// 符号にするための向き（app/models/pca-v5.bin）は固定。作り直すと全部計算し直しになる
import fs from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import * as T from '@huggingface/transformers';
import { makeIndex, hubAdjust } from '../app/lib/match.js';
import { createExtractor, cellMean, imageUrl, SIZE, FEATURE_VERSION, INDEX_VIEWS, CODE_BYTES, PCA_PATH, PATCH_VERSION, PATCH_BYTES, PATCH_PATH, selftestRgb } from '../app/lib/feature.js';
import { createHash } from 'node:crypto';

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
  let meta = { version: FEATURE_VERSION, bytes: CODE_BYTES, views, ids: [] };
  let vecs = [];
  try {
    const m = JSON.parse(await fs.readFile(path.join(DATA_DIR, 'emb.json'), 'utf8'));
    if (m.version === FEATURE_VERSION && m.views === views) {
      const buf = await fs.readFile(path.join(DATA_DIR, 'emb.bin'));
      const bin = new Uint8Array(buf.buffer, buf.byteOffset, buf.length);
      const per = CODE_BYTES * views;
      meta = m;
      vecs = m.ids.map((_, k) => bin.slice(k * per, (k + 1) * per));
    } else console.log('特徴の作り方が変わったので全部計算し直す');
  } catch {}

  // パッチの符号（なければ・作り方が変わったら、全部のカードで作る）
  const patches = new Map();
  try {
    if (meta.patchVersion === PATCH_VERSION) {
      const pb = await fs.readFile(path.join(DATA_DIR, 'patch.bin'));
      if (pb.length === meta.ids.length * PATCH_BYTES) meta.ids.forEach((id, k) => patches.set(id, new Uint8Array(pb.subarray(k * PATCH_BYTES, (k + 1) * PATCH_BYTES))));
    }
  } catch {}
  const have = new Set(meta.ids);
  const todo = [...new Set(cards.map((c) => c.i).filter((i) => i != null && !have.has(i)))];
  console.log(`特徴あり ${have.size} / 新しく計算 ${todo.length}`);
  const live0 = new Set(cards.map((c) => c.i));
  const todoPatch = meta.ids.filter((id) => live0.has(id) && !patches.has(id));
  if (todoPatch.length) console.log(`パッチの符号を作る ${todoPatch.length}`);
  if (!todo.length && !todoPatch.length && meta.selftest && meta.adj?.length === meta.ids.length && meta.binv) return;

  const f32 = (b) => new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
  const need = todo.length || todoPatch.length || !meta.selftest;
  const pb = need ? await fs.readFile(new URL(`../app/${PCA_PATH}`, import.meta.url)) : null;
  const pp = need ? await fs.readFile(new URL(`../app/${PATCH_PATH}`, import.meta.url)) : null;
  const extract = pb && (await createExtractor(T, {}, f32(pb), f32(pp)));
  const selftest = extract ? Array.from(cellMean((await extract(selftestRgb())).cells), (x) => +x.toFixed(5)) : meta.selftest;
  let done = 0, failed = 0;
  const queue = [...todo.map((id) => [id, true]), ...todoPatch.map((id) => [id, false])];
  const total = queue.length;
  async function worker() {
    while (queue.length) {
      const [id, isNew] = queue.shift();
      try {
        const img = await download(imageUrl(id));
        if (isNew) {
          const q = new Uint8Array(CODE_BYTES * views);
          for (const [k, view] of INDEX_VIEWS.entries()) {
            const r = await extract(await loadRgb(await degrade(img, view)));
            q.set(r.code, k * CODE_BYTES);
            if (k === 0) patches.set(id, r.patch);
          }
          meta.ids.push(id);
          vecs.push(q);
        } else patches.set(id, (await extract(await loadRgb(await degrade(img, INDEX_VIEWS[0])))).patch);
      } catch (e) {
        failed++;
        console.warn(`画像 ${id} 失敗: ${e.message}`);
      }
      if (++done % 200 === 0) console.log(`${done}/${total}`);
    }
  }
  await Promise.all(Array.from({ length: CONCURRENCY }, worker));

  // 今のカード一覧にない画像の特徴は捨てる（ファイルを大きくしない）
  const live = new Set(cards.map((c) => c.i));
  const keep = meta.ids.map((id, k) => [id, vecs[k]]).filter(([id]) => live.has(id));
  const per = CODE_BYTES * views;
  const out = new Uint8Array(keep.length * per);
  keep.forEach(([, v], k) => out.set(v, k * per));
  await fs.writeFile(path.join(DATA_DIR, 'emb.bin'), out);
  const ids = keep.map(([id]) => id);
  const pout = new Uint8Array(ids.length * PATCH_BYTES); // 作れなかったものは 0 のまま
  ids.forEach((id, k) => patches.has(id) && pout.set(patches.get(id), k * PATCH_BYTES));
  await fs.writeFile(path.join(DATA_DIR, 'patch.bin'), pout);
  // 2つの .bin は ids が同じなら中身も同じ。読みこみのときの ?v= に使う（毎時の更新で読み直さないように）
  const binv = createHash('sha1').update(`${FEATURE_VERSION}|${PATCH_VERSION}|${ids.join(',')}`).digest('hex').slice(0, 12);
  // 当たりやすさの補正（train/hub/ の店の写真の切り出しと比べる）
  const qb = await fs.readFile(new URL('../train/hub/queries.bin', import.meta.url));
  const qv = JSON.parse(await fs.readFile(new URL('../train/hub/queries.json', import.meta.url), 'utf8'));
  const adj = hubAdjust(makeIndex({ views, ids }, out), new Uint32Array(qb.buffer.slice(qb.byteOffset, qb.byteOffset + qb.length)), qv);
  await fs.writeFile(
    path.join(DATA_DIR, 'emb.json'),
    JSON.stringify({ version: FEATURE_VERSION, bytes: CODE_BYTES, views, ids, selftest, adj, patchVersion: PATCH_VERSION, binv }),
  );
  console.log(`保存 ${keep.length} 件（失敗 ${failed}）`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
}
