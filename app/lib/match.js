// 写真の符号を見本（emb.bin）と照らし合わせる。ブラウザと Node で共用。
import { CODE_BYTES } from './feature.js';

const WORDS = CODE_BYTES / 4;
const NBITS = CODE_BYTES * 8;
// 32ビットの中の 1 の数
function pop(x) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return (Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24);
}

// emb.json と emb.bin から照らし合わせ用のデータを作る
// meta.adj：見本ごとの「当たりやすさ」の補正（店の写真のどれとでも似やすい見本ほど大きい。点数から引く）
// patchBuf（patch.bin）があれば細かい見くらべにも使う
const u32 = (buf) => new Uint32Array(buf.buffer ? buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) : buf);
export function makeIndex(meta, buf, patchBuf) {
  const patch = patchBuf && patchBuf.byteLength === meta.ids.length * 4096 ? u32(patchBuf) : null;
  return { ...meta, adj: meta.adj ? Float32Array.from(meta.adj) : null, words: u32(buf), patch };
}

// 符号どうしの一致率（0〜1。関係ない絵どうしでだいたい 0.5）
function agree(words, off, q) {
  let h = 0;
  for (let j = 0; j < WORDS; j++) h += pop(words[off + j] ^ q[j]);
  return 1 - h / NBITS;
}
const asWords = (code) => new Uint32Array(code.buffer, code.byteOffset, WORDS);

// idx = makeIndex(...)、codes = 写真の符号（1つか配列）、viewIdx = 使う見本の版
// 返り値：似ている順の [{ n（見本の番号）, img（画像ID）, sim（一致率） }]
export function topMatches(idx, codes, viewIdx, k = 16) {
  const { views, ids, words, adj } = idx;
  const qs = (Array.isArray(codes) ? codes : [codes]).map(asWords);
  const vs = viewIdx || [...Array(views).keys()];
  const top = [];
  for (let n = 0; n < ids.length; n++) {
    let best = 0;
    for (const q of qs) for (const v of vs) best = Math.max(best, agree(words, (n * views + v) * WORDS, q));
    if (adj) best -= adj[n];
    if (top.length < k || best > top[top.length - 1].s) {
      top.push({ n, s: best });
      top.sort((a, b) => b.s - a.s);
      if (top.length > k) top.pop();
    }
  }
  return top.map(({ n, s }) => ({ n, img: ids[n], sim: s }));
}

// 見本どうしの似ている度（カード全体の版どうしの一致率）
export function imageSim(idx, a, b) {
  const pos = (idx._pos ||= new Map(idx.ids.map((id, k) => [id, k])));
  const { views, words } = idx;
  return agree(words, pos.get(a) * views * WORDS, words.subarray(pos.get(b) * views * WORDS, pos.get(b) * views * WORDS + WORDS));
}

// 見本ごとの「当たりやすさ」：店の写真から切り出した部分（queries）との一致率の上位 K 件の平均。
// 袋に入ったまま撮った見本などは、どの写真とも似やすく、関係ないカードが寄ってきてしまうので、
// その分（全体の平均との差の半分）を点数から引く
export function hubAdjust(idx, queries, queryViews, K = 10, weight = 0.5) {
  const { views, ids, words } = idx;
  const qs = queryViews.map((_, i) => queries.subarray(i * WORDS, (i + 1) * WORDS));
  const r = new Float32Array(ids.length);
  const top = new Float32Array(K);
  for (let n = 0; n < ids.length; n++) {
    top.fill(0);
    for (let i = 0; i < qs.length; i++) {
      let best = 0;
      for (const v of queryViews[i]) best = Math.max(best, agree(words, (n * views + v) * WORDS, qs[i]));
      if (best > top[K - 1]) {
        let j = K - 1;
        while (j > 0 && top[j - 1] < best) (top[j] = top[j - 1]), j--;
        top[j] = best;
      }
    }
    r[n] = top.reduce((a, b) => a + b, 0) / K;
  }
  const mean = r.reduce((a, b) => a + b, 0) / r.length;
  return Array.from(r, (x) => +(weight * (x - mean)).toFixed(4));
}

export const SAME_ART = 0.8; // これ以上なら同じ絵（未開封／開封など）とみなす（同じ絵の組は 0.8 以上、関係ない組の 99.9% は 0.64 以下）

// 同じ絵で「未開封／開封／Asia」だけが違うカードは写真では区別できないので1つの候補にまとめる。
// 「名前・型番が同じ」で「見本の画像どうしがほぼ同じ（SAME_ART 以上）」のときだけまとめる
// （同じ型番でもパラレルなど絵が違うものは別）。
// byImg: 画像ID → そのカードの一覧
// 細かい見くらべで候補を並べ直す。
// idx.patch = 見本ごとのパッチの符号（Uint32Array、1枚 PATCHES×4 語）、qp = 写真のパッチの符号（Uint8Array）
// fx, fy = 見えている範囲。写真のパッチ (y, x) を見本の (y*fy, x*fx) あたり（±1 マス）と比べる。
// 点 = パッチごとに一番合うところの一致率の、上位半分の平均 ＋ 全体の一致率（sim）
const PSIDE = 16, PN = PSIDE * PSIDE, PW = 4; // 128 ビット = 4 語
export const RERANK_K = 30;
export function rerank(idx, qp, fx, fy, matches) {
  if (!idx.patch || !qp) return matches;
  const pos = (idx._pos ||= new Map(idx.ids.map((id, k) => [id, k])));
  if (fx >= 0.9 && fy >= 0.9) fx = fy = 1;
  const q = new Uint32Array(qp.buffer, qp.byteOffset, PN * PW);
  // 写真のパッチごとに、比べる見本のパッチ（9 個）
  const nb = new Int32Array(PN * 9);
  for (let y = 0; y < PSIDE; y++)
    for (let x = 0; x < PSIDE; x++) {
      const ry = Math.floor((y + 0.5) * fy), rx = Math.floor((x + 0.5) * fx);
      let k = 0;
      for (let dy = -1; dy <= 1; dy++)
        for (let dx = -1; dx <= 1; dx++) {
          const yy = Math.min(PSIDE - 1, Math.max(0, ry + dy)), xx = Math.min(PSIDE - 1, Math.max(0, rx + dx));
          nb[(y * PSIDE + x) * 9 + k++] = yy * PSIDE + xx;
        }
    }
  const best = new Float32Array(PN);
  const out = matches.slice(0, RERANK_K).map((m) => {
    const n = pos.get(m.img);
    if (n == null) return { ...m, score: m.sim };
    const base = n * PN * PW;
    for (let p = 0; p < PN; p++) {
      let b = 0;
      const qo = p * PW;
      for (let k = 0; k < 9; k++) {
        const ro = base + nb[p * 9 + k] * PW;
        let h = 0;
        for (let w = 0; w < PW; w++) h += pop(idx.patch[ro + w] ^ q[qo + w]);
        if (128 - h > b) b = 128 - h;
      }
      best[p] = b / 128;
    }
    best.sort();
    let s = 0;
    for (let p = PN / 2; p < PN; p++) s += best[p];
    return { ...m, score: s / (PN / 2) + m.sim };
  });
  return out.sort((a, b) => b.score - a.score);
}

export function groupMatches(matches, byImg, idx, maxGroups = 7) {
  const groups = [];
  for (const m of matches) {
    const c0 = (byImg.get(m.img) || [])[0];
    if (!c0) continue;
    const key = `${c0.n}|${c0.m}`;
    const g = groups.find((g) => g.key === key && g.sim - m.sim < 0.03 && imageSim(idx, g.imgs[0], m.img) >= SAME_ART);
    if (g) g.imgs.push(m.img);
    else groups.push({ key, sim: m.sim, score: m.score, imgs: [m.img] });
    if (groups.length >= maxGroups) break;
  }
  return groups;
}
