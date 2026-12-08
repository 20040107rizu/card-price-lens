// カード画像 → 特徴ベクトル。ブラウザ（スキャン）と Node（事前計算）の両方でこのファイルを使い、
// 同じ前処理・同じモデルになるようにしている。
export const MODEL_ID = 'Xenova/dinov2-small';
export const MODEL_DTYPE = 'fp32';
export const SIZE = 224;
export const FEATURE_VERSION = 'dinov2s-fp32-mean-v3';
// 見本側は「店で小さく写ったカード」に近づけるため、縮めて少しぼかした版の特徴を持つ
// （テストで、きれいな画像のままより大きく当たりやすくなった）。1枚につき views 個のベクトル。
// 150px 版だけ：普通 85%/悪条件 21%、150px＋100px：普通 82%/悪条件 37%（1位正解率、scripts/eval.js 相当のテスト）
export const INDEX_VIEWS = [
  { width: 150, blur: 0.7, quality: 60 },
  { width: 100, blur: 0.9, quality: 55 },
];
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

// T = transformers.js モジュール（Node なら import、ブラウザなら CDN から）
export async function createExtractor(T, opts = {}) {
  const model = await T.AutoModel.from_pretrained(MODEL_ID, { dtype: MODEL_DTYPE, ...opts });

  // RGB の Uint8 配列 (SIZE×SIZE×3) を受け取って特徴を返す。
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
    // パッチ（絵の小さな区画）ごとの特徴の平均。テストでいちばん当たりやすかった
    const mean = new Float32Array(dim);
    for (let t = 1; t < tokens; t++) for (let j = 0; j < dim; j++) mean[j] += d[t * dim + j];
    return l2(mean);
  };
}

// 保存用に -127..127 の整数へ（384次元の単位ベクトルなので、各値はだいたい ±0.25 以内）
export const QSCALE = 127 * 4;
export function quantize(v) {
  const q = new Int8Array(v.length);
  for (let i = 0; i < v.length; i++) q[i] = Math.max(-127, Math.min(127, Math.round(v[i] * QSCALE)));
  return q;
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
