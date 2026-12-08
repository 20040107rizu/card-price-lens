// 写真の中のカードを判定する流れ（ブラウザと Node で共用）
//   1. カード検出AI（YOLO）で、カード1枚ずつの本来の枠（隠れている部分も含む）を出す
//   2. 右隣・下の段のカードに隠されている部分を引いて「見えている範囲」を出す
//   3. 見えている範囲を切り出し、見本の「同じ割合だけ見える版」と照らし合わせる
//   4. 細い帯しか見えないカードが右隣と同じ模様なら「同じカードが重なっている」とみなす
import { viewsFor, cellSim } from './feature.js';
import { topMatches, rerank, RERANK_K } from './match.js';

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
  for (const b of boxes) if (!kept.some((k) => boxIou(k, b) > iou || sameCorner(k, b))) kept.push(b);
  return kept;
}

// 左上の角がほぼ同じ枠は同じカード（隠れた部分の大きさの見積もりだけが違う、二重の検出）。
// 重ねて置いたカードは、ずれが小さくてもカードの幅の 15% 以上あるので区別できる
function sameCorner(a, b) {
  const w = Math.min(a.x2 - a.x1, b.x2 - b.x1), h = Math.min(a.y2 - a.y1, b.y2 - b.y1);
  return Math.abs(a.x1 - b.x1) < 0.08 * w && Math.abs(a.y1 - b.y1) < 0.08 * h;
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
      // （ふちが少し重なっているだけ＝幅の 15% 未満なら、隠れていないとみなす）
      if (Math.abs(o.y1 - b.y1) < 0.35 * h && o.x1 > b.x1 + 0.08 * w && o.x1 < Math.min(right, b.x2 - 0.15 * w) && ovY > 0.5 * h) {
        right = o.x1;
        coverRight = o;
      }
      // 下の段で上にかぶさっているカード（横に3割以上重なるもの）
      if (o.y1 > b.y1 + 0.2 * h && o.y1 < Math.min(bottom, b.y2 - 0.1 * h) && ovX > 0.3 * w) bottom = o.y1;
    }
    const x1 = Math.max(0, b.x1), y1 = Math.max(0, b.y1);
    return { ...b, vis: { x1, y1, x2: right, y2: bottom }, fx: (right - b.x1) / w, fy: (bottom - b.y1) / h, coverRight };
  });
}

// env: { crop(x1, y1, x2, y2) → RGB(SIZE×SIZE), extract(rgb) → { cells, code } }
// 返り値: 各カード { ...枠, matches, sim, sameAs（同じカードとみなした右隣の番号） }
export const STRIP_SAME = 0.72; // 細い帯と右隣の同じ部分がこれ以上似ていれば同じカード（実物の写真：同じ 0.67〜0.87、ちがう 0.45〜0.71）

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
      r.stripSim = cellSim(r.q.cells, qn.cells);
      if (r.stripSim > STRIP_SAME) r.sameAs = out.findIndex((x) => x.x1 === o.x1 && x.y1 === o.y1);
    }
    r.views = viewsFor(r.fx, r.fy);
    r.matches = rerank(idx, r.q.patch, r.fx, r.fy, topMatches(idx, r.q.code, r.views, RERANK_K));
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

// 一覧に並べる順（上の段から、段の中では左から）
export function readingOrder(dets) {
  const arr = [...dets].sort((a, b) => a.box.y + a.box.h / 2 - (b.box.y + b.box.h / 2));
  const rows = [];
  for (const d of arr) {
    const cy = d.box.y + d.box.h / 2;
    const row = rows.find((r) => Math.abs(r.cy - cy) < d.box.h * 0.5);
    if (row) row.items.push(d);
    else rows.push({ cy, items: [d] });
  }
  return rows.flatMap((r) => r.items.sort((a, b) => a.box.x - b.box.x));
}

// 写真全体でカードを探し、カードが小さく写っている（遠くから撮った）ときは
// 写真を重なりつきのマスに分けて拡大し、もう一度探して合わせる。
// runTile(sx, sy, sw, sh) → その範囲を検出AIにかけた枠（写真の座標、score つき）
export async function detectCards(runTile, W, H, { minDet = 45 } = {}) {
  let boxes = await runTile(0, 0, W, H);
  const fullScale = DET_SIZE / Math.max(W, H);
  const ws = boxes.map((b) => (b.x2 - b.x1) * fullScale).sort((a, b) => a - b);
  const med = ws.length ? ws[ws.length >> 1] : 0;
  if (ws.length >= 6 && med < minDet) {
    const n = Math.min(3, Math.ceil(minDet / Math.max(med, 1)));
    const tw = W / (n - (n - 1) * 0.15), th = H / (n - (n - 1) * 0.15);
    const edge = 3;
    for (let iy = 0; iy < n; iy++)
      for (let ix = 0; ix < n; ix++) {
        const sx = Math.round(ix * (W - tw) / (n - 1)), sy = Math.round(iy * (H - th) / (n - 1));
        const sw = Math.round(tw), sh = Math.round(th);
        for (const b of await runTile(sx, sy, sw, sh)) {
          // マスの切れ目で切れたカード（となりのマスに全部入っている）は使わない
          if ((b.x1 < sx + edge && sx > 0) || (b.y1 < sy + edge && sy > 0) || (b.x2 > sx + sw - edge && sx + sw < W) || (b.y2 > sy + sh - edge && sy + sh < H)) continue;
          b.score += 0.05; // 拡大して見たほうを少し優先
          boxes.push(b);
        }
      }
    boxes.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const b of boxes) if (!kept.some((k) => boxIou(k, b) > 0.5 || sameCorner(k, b))) kept.push(b);
    boxes = kept;
  }
  // まわりのカードよりずっと大きい枠（何枚分もまとめたもの）は外す
  const areas = boxes.map((b) => (b.x2 - b.x1) * (b.y2 - b.y1)).sort((a, b) => a - b);
  const ma = areas[areas.length >> 1] || 0;
  if (boxes.length >= 6) boxes = boxes.filter((b) => (b.x2 - b.x1) * (b.y2 - b.y1) < ma * 4.5);
  // カードの形（縦が横の約1.4倍）から大きく外れた枠も外す（写真のふちで切れたものはそのまま）
  return boxes.filter((b) => {
    const r = (b.y2 - b.y1) / Math.max(1, b.x2 - b.x1);
    const cut = b.x1 <= 2 || b.y1 <= 2 || b.x2 >= W - 2 || b.y2 >= H - 2;
    return cut || (r > 0.9 && r < 2.3);
  });
}
