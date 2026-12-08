// カード画像 → 特徴ベクトル。ブラウザ（スキャン）と Node（事前計算）の両方でこのファイルを使い、
// 同じ前処理・同じモデルになるようにしている。
export const MODEL_ID = 'Xenova/dinov2-small';
export const MODEL_DTYPE = 'fp32';
export const SIZE = 224;
export const FEATURE_VERSION = 'dinov2s-g4b128-v5';
// 見本側は「店で小さく写ったカード」に近づけるため、縮めて少しぼかした版の特徴を持つ
// （きれいな画像のままより当たりやすい）。1枚につき INDEX_VIEWS の数だけ持つ。
// fx, fy：カードの左上から横 fx・縦 fy だけを使った版（ショーケースで重なって左上しか見えないカード用）。
// 実際の写真では、下の段のカードで縦の半分〜3/4、右のカードで横の4割〜2/3 が隠れることが多い。
// width：カード全体の幅をこの px にしたときの大きさに縮める。
export const INDEX_VIEWS = [
  { fx: 1, fy: 1, width: 150, blur: 0.7, quality: 60 },
  { fx: 1, fy: 0.72, width: 150, blur: 0.7, quality: 60 },
  { fx: 1, fy: 0.52, width: 150, blur: 0.7, quality: 60 },
  { fx: 0.66, fy: 0.72, width: 150, blur: 0.7, quality: 60 },
  { fx: 0.66, fy: 0.52, width: 150, blur: 0.7, quality: 60 },
  { fx: 0.4, fy: 0.72, width: 150, blur: 0.7, quality: 60 },
  { fx: 0.4, fy: 0.52, width: 150, blur: 0.7, quality: 60 },
  { fx: 0.66, fy: 1, width: 150, blur: 0.7, quality: 60 },
  { fx: 0.4, fy: 1, width: 150, blur: 0.7, quality: 60 },
  { fx: 1, fy: 1, width: 100, blur: 0.9, quality: 55 },
];
const SMALL_FULL = 9; // カード全体をもっと小さく写した版（全体が見えているときだけ一緒に使う）

// 特徴の形：絵を 4×4 のマスに分け、マスごとの特徴（384次元）を 128 ビットの符号にしたもの。
// 絵の「どこに何があるか」が残るので、全体の平均より見分けやすい（実物の写真で 24/33 → 29/33）。
export const GRID = 4, CELLS = GRID * GRID, DIM = 384, BITS = 128;
export const CODE_BYTES = (CELLS * BITS) / 8; // 1つの版あたり 256 バイト
export const PCA_PATH = 'models/pca-v5.bin'; // 平均 DIM 個 + 向き BITS×DIM 個（float32）

// 細かい見くらべ用：絵を 16×16 の小さな四角（パッチ）に分け、それぞれを 128 ビットの符号にしたもの。
// 上の候補を、小さな四角ごとに「同じ場所（少しずれてもよい）に同じ模様があるか」で並べ直す。
// 値札などで隠れたところは合わないだけなので、合う半分だけで点を付ける。
// 符号にする向き（PATCH_PATH）は、店の写真の答え合わせ（train/labels）で学習したもの。
export const PATCH_VERSION = 'p16b128-v1';
export const PATCH_SIDE = 16, PATCHES = PATCH_SIDE * PATCH_SIDE, PATCH_BITS = 128;
export const PATCH_BYTES = (PATCHES * PATCH_BITS) / 8; // 1枚あたり 4096 バイト
export const PATCH_PATH = 'models/patch-v1.bin'; // 向き DIM×PATCH_BITS 個（float32、[d*PATCH_BITS+b]）

// 見えている範囲（カード全体に対する割合）に近い見本の版を選ぶ
export function viewsFor(fx, fy) {
  fx = Math.min(1, fx);
  fy = Math.min(1, fy);
  const order = INDEX_VIEWS.map((v, i) => [Math.abs(Math.log(v.fx / fx)) + Math.abs(Math.log(v.fy / fy)), i])
    .filter(([, i]) => i !== SMALL_FULL)
    .sort((a, b) => a[0] - b[0])
    .map(([, i]) => i);
  // 見えている範囲の見積もりは少しずれるので、近い2つの版で調べて良いほうを使う
  const out = order.slice(0, 2);
  if (out.includes(0)) out.push(SMALL_FULL);
  return out;
}

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

export function imageUrl(ochaId) {
  return `https://files.cardrush.media/onepiece/ocha_products/${ochaId}.webp`;
}

function l2(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= s;
  return v;
}

// pca = Float32Array（PCA_PATH の中身）
export function encoder(pca) {
  const mu = pca.subarray(0, DIM), W = pca.subarray(DIM, DIM + BITS * DIM);
  // cells（マスごとに単位ベクトル）→ 符号（マスごとに BITS ビット）
  return function encode(cells) {
    const code = new Uint8Array(CODE_BYTES);
    for (let c = 0; c < CELLS; c++) {
      const off = c * DIM;
      for (let b = 0; b < BITS; b++) {
        let s = 0;
        const w = b * DIM;
        for (let j = 0; j < DIM; j++) s += (cells[off + j] - mu[j]) * W[w + j];
        if (s > 0) code[(c * BITS + b) >> 3] |= 1 << (b & 7);
      }
    }
    return code;
  };
}

// マスの特徴の平均（GPU の答え合わせに使う）
export function cellMean(cells) {
  const m = new Float32Array(DIM);
  for (let c = 0; c < CELLS; c++) for (let j = 0; j < DIM; j++) m[j] += cells[c * DIM + j];
  return l2(m);
}

// 2つの cells の似ている度（マスごとのコサインの平均）
export function cellSim(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s / CELLS;
}

// T = transformers.js モジュール（Node なら import、ブラウザなら CDN から）
// extract(rgb) → { cells, code }。cells はマスごとに単位ベクトル（CELLS×DIM）、code は見本と同じ形の符号
export async function createExtractor(T, opts = {}, pca, patchDir) {
  const model = await T.AutoModel.from_pretrained(MODEL_ID, { dtype: MODEL_DTYPE, ...opts });
  const encode = pca ? encoder(pca) : null;

  // RGB の Uint8 配列 (SIZE×SIZE×3) を受け取る。
  // カードは縦長だが、切り落とさずに正方形へそのまま縮める（両方で同じにすることが大事）。
  return async function extract(rgb) {
    const n = SIZE * SIZE;
    const px = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < 3; c++) px[c * n + i] = (rgb[i * 3 + c] / 255 - MEAN[c]) / STD[c];
    }
    const pixel_values = new T.Tensor('float32', px, [1, 3, SIZE, SIZE]);
    const out = await model({ pixel_values });
    const h = out.last_hidden_state; // [1, 1+patches, dim]
    const [, tokens, dim] = h.dims;
    const d = h.data;
    const side = Math.round(Math.sqrt(tokens - 1)); // 16
    const cells = new Float32Array(CELLS * DIM);
    for (let t = 1; t < tokens; t++) {
      const py = Math.floor((t - 1) / side), px2 = (t - 1) % side;
      const c = Math.floor((py * GRID) / side) * GRID + Math.floor((px2 * GRID) / side);
      for (let j = 0; j < dim; j++) cells[c * DIM + j] += d[t * dim + j];
    }
    for (let c = 0; c < CELLS; c++) l2(cells.subarray(c * DIM, (c + 1) * DIM));
    return { cells, code: encode ? encode(cells) : null, patch: patchDir && tokens - 1 === PATCHES ? patchCode(d, dim, patchDir) : null };
  };
}

// パッチごとの特徴（最初の1つはまとめ用なので飛ばす）→ 符号。ビットの並びは見本の符号と同じ
function patchCode(d, dim, P) {
  const out = new Uint8Array(PATCH_BYTES);
  const z = new Float32Array(PATCH_BITS);
  for (let t = 0; t < PATCHES; t++) {
    z.fill(0);
    const base = (t + 1) * dim;
    for (let j = 0; j < dim; j++) {
      const v = d[base + j], row = j * PATCH_BITS;
      for (let b = 0; b < PATCH_BITS; b++) z[b] += v * P[row + b];
    }
    for (let b = 0; b < PATCH_BITS; b++) if (z[b] > 0) out[(t * PATCH_BITS + b) >> 3] |= 1 << (b & 7);
  }
  return out;
}

// GPU（WebGPU）で計算した結果が正しいかを確かめるための、決まった模様の画像。
// Node で計算した特徴を emb.json の selftest に入れておき、ブラウザで同じになるかを見る。
export function selftestRgb() {
  const rgb = new Uint8Array(SIZE * SIZE * 3);
  for (let y = 0; y < SIZE; y++)
    for (let x = 0; x < SIZE; x++) {
      const i = (y * SIZE + x) * 3;
      rgb[i] = (x * 7 + y * 3) & 255;
      rgb[i + 1] = ((x ^ y) * 5) & 255;
      rgb[i + 2] = Math.round(128 + 127 * Math.sin(x / 9) * Math.cos(y / 13));
    }
  return rgb;
}
