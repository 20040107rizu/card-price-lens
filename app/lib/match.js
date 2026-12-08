// 特徴ベクトルを見本（emb.bin）と照らし合わせる。ブラウザと Node で共用。
import { QSCALE } from './feature.js';

// idx = { dim, views, ids, vec: Int8Array }
// 返り値：似ている順の [{ n（見本の番号）, img（画像ID）, sim（0〜1） }]
export function topMatches(idx, queries, k = 16) {
  const { dim, views, ids, vec } = idx;
  const qs = Array.isArray(queries) ? queries : [queries];
  const scores = new Float32Array(ids.length);
  for (let n = 0; n < ids.length; n++) {
    let best = -1e9;
    for (const q of qs) {
      for (let v = 0; v < views; v++) {
        const off = (n * views + v) * dim;
        let s = 0;
        for (let j = 0; j < dim; j++) s += vec[off + j] * q[j];
        if (s > best) best = s;
      }
    }
    scores[n] = best;
  }
  // 上位 k 件だけ取り出す
  const top = [];
  for (let n = 0; n < ids.length; n++) {
    const s = scores[n];
    if (top.length < k || s > top[top.length - 1].s) {
      top.push({ n, s });
      top.sort((a, b) => b.s - a.s);
      if (top.length > k) top.pop();
    }
  }
  return top.map(({ n, s }) => ({ n, img: ids[n], sim: s / QSCALE }));
}

// 見本どうしの似ている度（1枚目の見本ベクトルどうしのコサイン）
function imageSim(idx, a, b) {
  const { dim, views, vec } = idx;
  const pos = (idx._pos ||= new Map(idx.ids.map((id, k) => [id, k])));
  const oa = pos.get(a) * views * dim, ob = pos.get(b) * views * dim;
  let s = 0, na = 0, nb = 0;
  for (let j = 0; j < dim; j++) {
    s += vec[oa + j] * vec[ob + j];
    na += vec[oa + j] * vec[oa + j];
    nb += vec[ob + j] * vec[ob + j];
  }
  return s / Math.sqrt(na * nb || 1);
}

// 同じ絵で「未開封／開封／Asia」だけが違うカードは写真では区別できないので1つの候補にまとめる。
// 「名前・型番が同じ」で「見本の画像どうしがほぼ同じ（0.93以上）」のときだけまとめる
// （同じ型番でもパラレルなど絵が違うものは別。絵が違う組の99%は0.87以下だった）。
// byImg: 画像ID → そのカードの一覧
export function groupMatches(matches, byImg, idx, maxGroups = 7) {
  const groups = [];
  for (const m of matches) {
    const c0 = (byImg.get(m.img) || [])[0];
    if (!c0) continue;
    const key = `${c0.n}|${c0.m}`;
    const g = groups.find((g) => g.key === key && g.sim - m.sim < 0.05 && imageSim(idx, g.imgs[0], m.img) >= 0.93);
    if (g) g.imgs.push(m.img);
    else groups.push({ key, sim: m.sim, imgs: [m.img] });
    if (groups.length >= maxGroups) break;
  }
  return groups;
}
