// 写真の中のカードを判定する流れ（ブラウザと Node で共用）
//   1. カード検出AI（YOLO）で、カード1枚ずつの本来の枠（隠れている部分も含む）を出す
//   2. 右隣・下の段のカードに隠されている部分を引いて「見えている範囲」を出す
//   3. 見えている範囲を切り出し、見本の「同じ割合だけ見える版」と照らし合わせる
//   4. 細い帯しか見えないカードが右隣と同じ模様なら「同じカードが重なっている」とみなす
import { viewsFor, QSCALE } from './feature.js';

export const DET_SIZE = 640;

// YOLO の出力 [1, 5, N]（cx, cy, w, h, score）を写真の座標の枠にする
// lb: { scale, padX, padY }（写真 → 640×640 への変換）
export function decodeYolo(data, n, lb, { conf = 0.3, iou = 0.7 } = {}) {
  const boxes = [];
  for (let i = 0; i < n; i++) {
    const s = data[4 * n + i];
    if (s < conf) continue;
    const cx = data[i], cy = data[n + i], w = data[2 * n + i], h = data[3 * n + i];
    boxes.push({
      x1: (cx - w / 2 - lb.padX) / lb.scale,
      y1: (cy - h / 2 - lb.padY) / lb.scale,
      x2: (cx + w / 2 - lb.padX) / lb.scale,
      y2: (cy + h / 2 - lb.padY) / lb.scale,
      score: s,
    });
  }
  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const b of boxes) if (!kept.some((k) => boxIou(k, b) > iou)) kept.push(b);
  return kept;
}

export function boxIou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1), x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter || 1);
}

// 見えている範囲。並べ方は「右のカードが左のカードの上」「下の段が上の段の上」とみなす
export function visibleRegions(boxes, imgW, imgH) {
  return boxes.map((b) => {
    const w = b.x2 - b.x1, h = b.y2 - b.y1;
    let right = Math.min(b.x2, imgW), bottom = Math.min(b.y2, imgH);
    let coverRight = null;
    for (const o of boxes) {
      if (o === b) continue;
      const ovY = Math.min(b.y2, o.y2) - Math.max(b.y1, o.y1);
      const ovX = Math.min(b.x2, o.x2) - Math.max(b.x1, o.x1);
      // 同じ段で右にずれて重なっているカード
      if (Math.abs(o.y1 - b.y1) < 0.35 * h && o.x1 > b.x1 + 0.08 * w && o.x1 < right && ovY > 0.5 * h) {
        right = o.x1;
        coverRight = o;
      }
      // 下の段で上にかぶさっているカード（横に3割以上重なるもの）
      if (o.y1 > b.y1 + 0.2 * h && o.y1 < bottom && ovX > 0.3 * w) bottom = o.y1;
    }
    const x1 = Math.max(0, b.x1), y1 = Math.max(0, b.y1);
    return { ...b, vis: { x1, y1, x2: right, y2: bottom }, fx: (right - b.x1) / w, fy: (bottom - b.y1) / h, coverRight };
  });
}

// 見本との照らし合わせ（使う版をしぼる）
export function matchViews(idx, q, viewIdx, k = 16) {
  const { dim, views, ids, vec } = idx;
  const top = [];
  for (let n = 0; n < ids.length; n++) {
    let best = -1e9;
    for (const v of viewIdx) {
      const off = (n * views + v) * dim;
      let s = 0;
      for (let j = 0; j < dim; j++) s += vec[off + j] * q[j];
      if (s > best) best = s;
    }
    if (top.length < k || best > top[top.length - 1].s) {
      top.push({ n, s: best });
      top.sort((a, b) => b.s - a.s);
      if (top.length > k) top.pop();
    }
  }
  return top.map(({ n, s }) => ({ n, img: ids[n], sim: s / QSCALE }));
}

const cos = (a, b) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};

// env: { crop(x1, y1, x2, y2) → RGB(SIZE×SIZE), extract(rgb) → 特徴 }
// 返り値: 各カード { ...枠, matches, sim, sameAs（同じカードとみなした右隣の番号） }
export async function analyzeCards(regions, idx, env, onProgress) {
  const out = regions.map((r) => ({ ...r }));
  // 見えている部分が大きいものから判定（帯の判定で右隣の結果を使うため）
  const order = [...out.keys()].sort((a, b) => out[b].fx * out[b].fy - out[a].fx * out[a].fy);
  let done = 0;
  for (const i of order) {
    const r = out[i];
    const { x1, y1, x2, y2 } = r.vis;
    if (x2 - x1 < 6 || y2 - y1 < 6) continue;
    r.q = await env.extract(env.crop(x1, y1, x2, y2));
    // 細い帯：右隣のカードの同じ部分と同じ模様なら、同じカードが重ねて置かれている
    if (r.fx < 0.45 && r.coverRight) {
      const o = r.coverRight;
      const qn = await env.extract(env.crop(o.x1, o.y1, o.x1 + (x2 - x1), o.y1 + (y2 - y1)));
      r.stripSim = cos(r.q, qn);
      if (r.stripSim > 0.85) r.sameAs = out.findIndex((x) => x.x1 === o.x1 && x.y1 === o.y1);
    }
    r.views = viewsFor(r.fx, r.fy);
    r.matches = matchViews(idx, r.q, r.views);
    r.sim = r.matches[0].sim;
    onProgress?.(++done, out.length);
  }
  // 同じカードの鎖（6 6 6 など）をたどって、いちばん見えているカードの結果を使う
  for (const r of out) {
    let t = r, guard = 0;
    while (t.sameAs != null && t.sameAs >= 0 && guard++ < 10) t = out[t.sameAs];
    if (t !== r) r.root = out.indexOf(t);
  }
  return out;
}
