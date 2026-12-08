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
export function makeIndex(meta, buf) {
  return { ...meta, words: new Uint32Array(buf.buffer ? buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) : buf) };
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
  const { views, ids, words } = idx;
  const qs = (Array.isArray(codes) ? codes : [codes]).map(asWords);
  const vs = viewIdx || [...Array(views).keys()];
  const top = [];
  for (let n = 0; n < ids.length; n++) {
    let best = 0;
    for (const q of qs) for (const v of vs) best = Math.max(best, agree(words, (n * views + v) * WORDS, q));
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

export const SAME_ART = 0.8; // これ以上なら同じ絵（未開封／開封など）とみなす（同じ絵の組は 0.8 以上、関係ない組の 99.9% は 0.64 以下）

// 同じ絵で「未開封／開封／Asia」だけが違うカードは写真では区別できないので1つの候補にまとめる。
// 「名前・型番が同じ」で「見本の画像どうしがほぼ同じ（SAME_ART 以上）」のときだけまとめる
// （同じ型番でもパラレルなど絵が違うものは別）。
// byImg: 画像ID → そのカードの一覧
export function groupMatches(matches, byImg, idx, maxGroups = 7) {
  const groups = [];
  for (const m of matches) {
    const c0 = (byImg.get(m.img) || [])[0];
    if (!c0) continue;
    const key = `${c0.n}|${c0.m}`;
    const g = groups.find((g) => g.key === key && g.sim - m.sim < 0.03 && imageSim(idx, g.imgs[0], m.img) >= SAME_ART);
    if (g) g.imgs.push(m.img);
    else groups.push({ key, sim: m.sim, imgs: [m.img] });
    if (groups.length >= maxGroups) break;
  }
  return groups;
}
