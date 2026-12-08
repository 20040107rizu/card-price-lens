// 写真からカードらしい四角形を見つける（OpenCV.js）。ブラウザと Node の両方で使う。
// ここでは「多めに拾う」だけ。本当にカードかどうかは、画像認識で見本と似ているかで決める。
const CARD_RATIO = 88 / 63; // 縦 / 横 ≒ 1.397

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// 4点を「左上・右上・右下・左下」に並べる
function orderQuad(pts) {
  const c = pts.reduce((s, p) => [s[0] + p[0] / 4, s[1] + p[1] / 4], [0, 0]);
  const sorted = [...pts].sort((a, b) => Math.atan2(a[1] - c[1], a[0] - c[0]) - Math.atan2(b[1] - c[1], b[0] - c[0]));
  // atan2 の順で 左上→右上→右下→左下 になるように回す
  let start = 0;
  let best = Infinity;
  sorted.forEach((p, k) => {
    const v = p[0] + p[1];
    if (v < best) ((best = v), (start = k));
  });
  return [0, 1, 2, 3].map((k) => sorted[(start + k) % 4]);
}

function quadInfo(q) {
  const w = (dist(q[0], q[1]) + dist(q[3], q[2])) / 2;
  const h = (dist(q[0], q[3]) + dist(q[1], q[2])) / 2;
  const xs = q.map((p) => p[0]), ys = q.map((p) => p[1]);
  return {
    w, h,
    box: { x: Math.min(...xs), y: Math.min(...ys), w: Math.max(...xs) - Math.min(...xs), h: Math.max(...ys) - Math.min(...ys) },
  };
}

export function iou(a, b) {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a.w * a.h + b.w * b.h - inter || 1);
}

// rgba: { data: Uint8ClampedArray, width, height }
// 返り値: [{ quad: [[x,y]x4]（元の写真の座標・左上から時計回り）, box, landscape }]
export function findCardQuads(cv, rgba, { maxSide = 1600 } = {}) {
  const src = cv.matFromImageData(rgba);
  const scale = Math.min(1, maxSide / Math.max(rgba.width, rgba.height));
  const small = new cv.Mat();
  cv.resize(src, small, new cv.Size(Math.round(rgba.width * scale), Math.round(rgba.height * scale)), 0, 0, cv.INTER_AREA);
  src.delete();
  const gray = new cv.Mat();
  cv.cvtColor(small, gray, cv.COLOR_RGBA2GRAY);
  small.delete();
  const blur = new cv.Mat();
  cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0);

  const W = gray.cols, H = gray.rows;
  const minSide = Math.max(W, H) * 0.025; // 写真の幅の 2.5% より小さいものは無視
  const maxArea = W * H * 0.6;
  const out = [];

  const addContours = (bin) => {
    const contours = new cv.MatVector();
    const hier = new cv.Mat();
    cv.findContours(bin, contours, hier, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);
    for (let i = 0; i < contours.size(); i++) {
      const c = contours.get(i);
      const area = cv.contourArea(c);
      if (area < minSide * minSide * CARD_RATIO * 0.8 || area > maxArea) {
        c.delete();
        continue;
      }
      const rr = cv.minAreaRect(c);
      const rw = rr.size.width, rh = rr.size.height;
      const long = Math.max(rw, rh), short = Math.min(rw, rh);
      const ratio = long / short;
      const fill = area / (rw * rh);
      if (short >= minSide && ratio > 1.2 && ratio < 1.62 && fill > 0.72) {
        const pts = cv.RotatedRect.points(rr).map((p) => [p.x, p.y]);
        out.push(pts);
      }
      // ゆがんだ（斜めから撮った）四角形
      const approx = new cv.Mat();
      cv.approxPolyDP(c, approx, 0.03 * cv.arcLength(c, true), true);
      if (approx.rows === 4 && cv.isContourConvex(approx)) {
        const pts = [];
        for (let k = 0; k < 4; k++) pts.push([approx.data32S[k * 2], approx.data32S[k * 2 + 1]]);
        const q = orderQuad(pts);
        const { w, h } = quadInfo(q);
        const r = Math.max(w, h) / Math.min(w, h);
        if (Math.min(w, h) >= minSide && r > 1.2 && r < 1.62) out.push(pts);
      }
      approx.delete();
      c.delete();
    }
    contours.delete();
    hier.delete();
  };

  const k3 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3));
  // 1) ふち（エッジ）から。しきい値を変えて2回、ふちをつなげる版も
  for (const [lo, hi] of [[30, 90], [60, 160]]) {
    const edges = new cv.Mat();
    cv.Canny(blur, edges, lo, hi);
    addContours(edges);
    const dil = new cv.Mat();
    cv.dilate(edges, dil, k3);
    addContours(dil);
    edges.delete();
    dil.delete();
  }
  // 2) 明るさで白黒に分けた版（背景とカードの明るさの差から）
  for (const inv of [false, true]) {
    const th = new cv.Mat();
    cv.adaptiveThreshold(blur, th, 255, cv.ADAPTIVE_THRESH_MEAN_C, inv ? cv.THRESH_BINARY_INV : cv.THRESH_BINARY, (Math.round(minSide * 2) | 1), 4);
    const op = new cv.Mat();
    cv.morphologyEx(th, op, cv.MORPH_OPEN, k3);
    addContours(op);
    th.delete();
    op.delete();
  }
  k3.delete();
  gray.delete();
  blur.delete();

  // 元の写真の座標に戻し、ほぼ同じ四角形は1つにまとめる
  const cands = [];
  for (const pts of out) {
    const q = orderQuad(pts.map(([x, y]) => [x / scale, y / scale]));
    const info = quadInfo(q);
    if (cands.some((c) => iou(c.box, info.box) > 0.9)) continue;
    cands.push({ quad: q, box: info.box, landscape: info.w > info.h });
  }
  return cands;
}

// 四角形の中身をまっすぐにして size×size の RGB にする（カードは縦長のまま正方形へ縮める＝見本と同じ）
// landscape（横向きに写ったカード）は rotate で 90° / 270° を選ぶ
export function warpQuad(cv, srcMat, quad, size, rotate = 0) {
  let q = quad;
  if (rotate === 90) q = [quad[3], quad[0], quad[1], quad[2]];
  if (rotate === 270) q = [quad[1], quad[2], quad[3], quad[0]];
  // 小さいカードをいきなり 224 にすると荒れるので、一度大きめに直してから縮める
  const { w, h } = quadInfo(q);
  const mid = Math.max(size, Math.min(size * 2, Math.round(Math.max(w, h))));
  const from = cv.matFromArray(4, 1, cv.CV_32FC2, q.flat());
  const to = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, mid, 0, mid, mid, 0, mid]);
  const M = cv.getPerspectiveTransform(from, to);
  const warped = new cv.Mat();
  cv.warpPerspective(srcMat, warped, M, new cv.Size(mid, mid), cv.INTER_AREA, cv.BORDER_REPLICATE);
  const fin = new cv.Mat();
  cv.resize(warped, fin, new cv.Size(size, size), 0, 0, cv.INTER_AREA);
  const d = fin.data;
  const ch = fin.channels();
  const rgb = new Uint8Array(size * size * 3);
  for (let i = 0, j = 0; i < size * size; i++) {
    rgb[j++] = d[i * ch];
    rgb[j++] = d[i * ch + 1];
    rgb[j++] = d[i * ch + 2];
  }
  [from, to, M, warped, fin].forEach((m) => m.delete());
  return rgb;
}

// 照らし合わせのあと：見本とよく似た候補だけ残し、重なったものは一番似ているものだけにする
export function pickDetections(scored, { minSim = 0.62, overlap = 0.3 } = {}) {
  const ok = scored.filter((s) => s.sim >= minSim).sort((a, b) => b.sim - a.sim);
  const kept = [];
  for (const s of ok) {
    if (kept.some((k) => iou(k.box, s.box) > overlap || contains(k.box, s.box) || contains(s.box, k.box))) continue;
    kept.push(s);
  }
  return kept;
}
function contains(a, b) {
  // b の大部分が a の中に入っている（ローダーの外枠と中のカード、など）
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w), y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (b.w * b.h) > 0.7;
}

// 写真の中で読みやすい順（上の段から、左から）に並べる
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

// OpenCV.js の準備ができるまで待つ。cv 自身が then を持つ（Emscripten）ので、そのまま resolve すると永遠に待つ。
// そのため { cv } に包んで返す。
export function cvReady(cv) {
  return new Promise((resolve) => {
    const check = () => (cv.Mat ? resolve({ cv }) : setTimeout(check, 50));
    check();
  });
}
