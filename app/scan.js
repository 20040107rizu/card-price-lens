// スキャン：カメラ（無音）で撮る → 写っているカードを自動で全部見つけて判定 → 一覧と合計を出す
// 画像認識はすべてスマホのブラウザの中で動く（写真はどこにも送らない）。
import { createExtractor, cellMean, imageUrl, SIZE, FEATURE_VERSION, PCA_PATH, PATCH_PATH, PATCH_VERSION, selftestRgb, viewsFor } from './lib/feature.js';
import { groupMatches, makeIndex, topMatches } from './lib/match.js';
import { DET_SIZE, decodeYolo, detectCards, visibleRegions, analyzeCards, readingOrder } from './lib/pipeline.js';
import { itemHtml, yen, esc } from './app.js';

const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5';
const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0-dev.20250409-89f8206ba4/dist/';
const DET_MODEL = 'models/card-det.onnx'; // カードの位置を見つけるAI（train/ で学習）
// 似ている度＝見本との符号の一致率（関係ないカードどうしでも 0.5 前後、99% は 0.6 以下）
const MIN_SIM = 0.6; // これより似ていないものは「見つからない」扱い
const SURE_SIM = 0.65; // これ以上で、しかも
const SURE_GAP = 0.015; // 2番目の候補（ちがう絵）よりこれだけ上なら自信あり
// 細かい見くらべをしたとき：1位と「名前・型番がちがう」次の候補との点の差で決める
// （店の写真の答え合わせで、差 0.03 以上なら 99% 正解）
const SURE_SCORE_GAP = 0.03;
function isSure(b) {
  if (b.pending || !b.groups?.length) return false;
  const g = b.groups;
  if (g[0].score != null) {
    const other = g.find((x) => x.key !== g[0].key);
    return b.sim >= MIN_SIM && g[0].score - (other?.score ?? 0) >= SURE_SCORE_GAP;
  }
  return b.sim >= SURE_SIM && g[0].sim - (g[1]?.sim ?? 0) >= SURE_GAP;
}
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

let S; // app.js のデータ
let ready = false;

// アプリを開いたときにボタンだけつないでおく（重い準備はスキャン画面を開いたときに始める）
export function bind(state) {
  S = state;
  if (ready) return;
  ready = true;
  bindUi();
}
export function prepare(state) {
  bind(state);
  warmUp();
}

/* ---------------- 準備（モデル・見本・OpenCV） ---------------- */
const P = { model: null, index: null, cv: null };
const progress = { model: 0, det: 0 };
function setModelState(html) {
  $('#model-state').innerHTML = html;
}
// 準備に失敗したときの表示。メモリ不足は、ページを読みこみ直すと直ることが多い
function failMsg(what, e) {
  if (/memory|メモリ/i.test(e?.message || '')) {
    return `⚠️ スマホのメモリが足りず、${what}の準備ができませんでした。<br>ほかのタブやアプリを閉じてから <button class="reload-btn" onclick="location.reload()">ページを読みこみ直す</button>`;
  }
  return `⚠️ ${what}の準備に失敗しました：${esc(e.message)} <button class="reload-btn" onclick="location.reload()">読みこみ直す</button>`;
}
function showPrep() {
  const parts = [];
  if (progress.model < 1) parts.push(`画像認識 ${Math.round(progress.model * 100)}%`);
  if (progress.det < 1) parts.push(`カード検出 ${Math.round(progress.det * 100)}%`);
  setModelState(parts.length ? `<span class="spinner"></span> 準備中… ${parts.join('・')}（初回だけ合計約110MB。Wi-Fi のときにどうぞ）` : '✅ 準備ができました');
}

function loadIndex() {
  return (P.index ||= (async () => {
    const meta = await fetch(`data/emb.json?v=${S.fetchedAt}`).then((r) => r.json());
    if (meta.version !== FEATURE_VERSION) throw new Error('見本データの形式が古いです。ページを再読みこみしてください');
    // .bin はカードが増えたときだけ変わる（binv）ので、毎時の更新ごとに読み直さない
    const v = meta.binv || S.fetchedAt;
    const [bin, patch] = await Promise.all([
      fetch(`data/emb.bin?v=${v}`).then((r) => r.arrayBuffer()),
      // 細かい見くらべ用（なくても動く）
      meta.patchVersion === PATCH_VERSION ? fetch(`data/patch.bin?v=${v}`).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null) : null,
    ]);
    return makeIndex(meta, bin, patch);
  })().catch((e) => {
    P.index = null;
    throw e;
  }));
}

function loadModel() {
  return (P.model ||= (async () => {
    showPrep();
    const T = await import(TRANSFORMERS_URL);
    T.env.allowLocalModels = false;
    const files = {};
    const progress_callback = (p) => {
      if (p.status === 'progress' && p.total) {
        files[p.file] = [p.loaded, p.total];
        const [l, t] = Object.values(files).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
        progress.model = l / t;
        showPrep();
      }
    };
    const [idx, pca, pdir] = await Promise.all([
      loadIndex(),
      fetch(`${PCA_PATH}?v=${FEATURE_VERSION}`).then((r) => r.arrayBuffer()).then((b) => new Float32Array(b)),
      fetch(`${PATCH_PATH}?v=${PATCH_VERSION}`).then((r) => (r.ok ? r.arrayBuffer() : null)).then((b) => b && new Float32Array(b)).catch(() => null),
    ]);
    // GPU が使えれば速い。ただし端末によって結果がおかしくなることがあるので、決まった模様で答え合わせする
    // 先に GPU があるか確かめる（ないのに試すと、そのあと CPU でも動かなくなることがある）
    const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
    if (adapter) {
      try {
        const ex = await createExtractor(T, { device: 'webgpu', progress_callback }, pca, pdir);
        if (idx.selftest && cosine(cellMean((await ex(selftestRgb())).cells), idx.selftest) > 0.98) {
          progress.model = 1;
          showPrep();
          return { extract: ex, device: 'GPU' };
        }
        console.warn('WebGPU の結果が合わないので CPU で計算する');
      } catch (e) {
        console.warn('WebGPU が使えない', e);
      }
    }
    const ex = await createExtractor(T, { progress_callback }, pca, pdir);
    progress.model = 1;
    showPrep();
    return { extract: ex, device: 'CPU' };
  })().catch((e) => {
    P.model = null;
    setModelState(failMsg('画像認識', e));
    throw e;
  }));
}
function cosine(v, w) {
  let s = 0, n = 0;
  for (let i = 0; i < v.length; i++) ((s += v[i] * w[i]), (n += w[i] * w[i]));
  return s / Math.sqrt(n);
}

// カードの位置を見つけるAI（YOLO）を onnxruntime-web で動かす
function loadDetector() {
  return (P.det ||= (async () => {
    progress.det = 0.01;
    showPrep();
    const ort = await import(`${ORT_URL}ort.wasm.min.mjs`);
    ort.env.wasm.wasmPaths = ORT_URL;
    ort.env.wasm.numThreads = 1; // スマホでメモリを使いすぎないように（このモデルは小さいので1つで十分）
    const buf = await fetch(DET_MODEL).then((r) => {
      if (!r.ok) throw new Error('カード検出AIを読みこめませんでした');
      return r.arrayBuffer();
    });
    progress.det = 0.5;
    showPrep();
    const session = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
    progress.det = 1;
    showPrep();
    return { ort, session };
  })().catch((e) => {
    P.det = null;
    setModelState(failMsg('カード検出', e));
    throw e;
  }));
}

// 一度に全部読むとメモリが足りなくなる端末があるので、順番に読む
let warm = null;
function warmUp() {
  return (warm ||= loadDetector()
    .then(() => loadIndex())
    .then(() => loadModel())
    .catch(() => {})
    .finally(() => (warm = null)));
}

/* ---------------- カメラ（シャッター音なし） ---------------- */
let stream = null;
async function openCamera() {
  warmUp();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 4096 }, height: { ideal: 3072 } },
    });
  } catch (e) {
    alert(`カメラを使えませんでした（${e.name}）。\nブラウザの設定でカメラを許可するか、「写真から選ぶ」を使ってください。`);
    return;
  }
  const v = $('#video');
  v.srcObject = stream;
  $('#cam').hidden = false;
  await v.play().catch(() => {});
  const track = stream.getVideoTracks()[0];
  const cap = track.getCapabilities?.() || {};
  const z = $('#cam-zoom');
  if (cap.zoom && cap.zoom.max > cap.zoom.min) {
    z.hidden = false;
    z.min = cap.zoom.min;
    z.max = Math.min(cap.zoom.max, 10);
    z.step = cap.zoom.step || 0.1;
    z.value = track.getSettings().zoom || cap.zoom.min;
    $('#cam-zoom-v').textContent = `${(+z.value).toFixed(1)}×`;
    z.oninput = () => {
      track.applyConstraints({ advanced: [{ zoom: +z.value }] }).catch(() => {});
      $('#cam-zoom-v').textContent = `${(+z.value).toFixed(1)}×`;
    };
  } else z.hidden = true;
}
function closeCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  $('#cam').hidden = true;
}
function shoot() {
  const v = $('#video');
  if (!v.videoWidth) return;
  // 動画の1コマを切り出すだけなので音は出ない
  const c = document.createElement('canvas');
  c.width = v.videoWidth;
  c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  const f = $('#flash');
  f.classList.add('on');
  requestAnimationFrame(() => requestAnimationFrame(() => f.classList.remove('on')));
  navigator.vibrate?.(15);
  closeCamera();
  startEdit(c);
}
async function fromFile(file) {
  warmUp();
  const bmp = await createImageBitmap(file, { imageOrientation: 'from-image' }).catch(async () => {
    const img = new Image();
    img.src = URL.createObjectURL(file);
    await img.decode();
    return img;
  });
  const c = document.createElement('canvas');
  c.width = bmp.width;
  c.height = bmp.height;
  c.getContext('2d').drawImage(bmp, 0, 0);
  startEdit(c);
}

/* ---------------- 写真の画面 ---------------- */
// boxes: [{ quad, box, groups, pick, sim, manual }]
const E = { src: null, boxes: [], open: -1, mode: 'pan', zoom: 1, run: 0 };

function startEdit(canvas) {
  E.src = canvas;
  E.boxes = [];
  E.open = -1;
  const p = $('#photo');
  p.width = canvas.width;
  p.height = canvas.height;
  p.getContext('2d').drawImage(canvas, 0, 0);
  $('#boxes').setAttribute('viewBox', `0 0 ${canvas.width} ${canvas.height}`);
  $('#scan-start').hidden = true;
  $('#edit').hidden = false;
  window.scrollTo(0, 0);
  setZoom(1);
  setMode('pan');
  render();
  autoDetect();
}

function setMode(m) {
  E.mode = m;
  $$('#mode button').forEach((b) => b.classList.toggle('on', b.dataset.v === m));
  $('#stage').classList.toggle('select', m === 'select');
}
function setZoom(z) {
  const st = $('#stage');
  const cx = (st.scrollLeft + st.clientWidth / 2) / (st.scrollWidth || 1);
  const cy = (st.scrollTop + st.clientHeight / 2) / (st.scrollHeight || 1);
  E.zoom = z;
  $$('#zoom button').forEach((b) => b.classList.toggle('on', +b.dataset.v === z));
  $('#stage-inner').style.width = `${z * 100}%`;
  st.scrollLeft = cx * st.scrollWidth - st.clientWidth / 2;
  st.scrollTop = cy * st.scrollHeight - st.clientHeight / 2;
}

const level = (b) => (b.pending ? 'pending' : isSure(b) ? 'sure' : 'unsure');

function drawBoxes(temp) {
  const W = E.src.width;
  const fs = Math.max(12, W / 90);
  const poly = (q) => `<polygon points="${q.map((p) => p.join(',')).join(' ')}" style="stroke-width:${fs / 6}"/>`;
  // 番号は枠の内側の左上に出す（重なった並べ方だと、上に出すと上の段のカードにかぶる）
  const label = (q, t) => {
    const [lx, ly] = q[0];
    return `<rect x="${lx}" y="${ly}" width="${fs * (String(t).length * 0.62 + 0.6)}" height="${fs * 1.2}" rx="${fs / 5}"/>
      <text x="${lx + fs * 0.3}" y="${ly + fs * 0.95}" style="font-size:${fs}px">${t}</text>`;
  };
  let svg = E.boxes
    .map((b, k) => `<g class="det ${level(b)} ${k === E.open ? 'open' : ''}" data-k="${k}">
        ${poly(b.quad)}${(b.extra || []).map(poly).join('')}
        ${label(b.quad, k + 1)}${(b.extra || []).map((q) => label(q, k + 1)).join('')}
      </g>`)
    .join('');
  if (temp) svg += `<rect class="drawing" x="${temp.x}" y="${temp.y}" width="${temp.w}" height="${temp.h}" style="stroke-width:${fs / 5}"/>`;
  $('#boxes').innerHTML = svg;
}

function thumbOf(b) {
  const c = document.createElement('canvas');
  c.width = 92;
  c.height = 128;
  const { x, y, w, h } = b.box;
  c.getContext('2d').drawImage(E.src, x, y, w, h, 0, 0, 92, 128);
  return c;
}

// グループ（同じ絵のカードのまとまり）の価格：1種類ならその値段、複数なら幅
function groupEntries(g) {
  return g.imgs.flatMap((i) => S.byImg.get(i) || []).sort((a, c) => c.a - a.a);
}
function priceText(entries) {
  if (!entries.length) return '-';
  const hi = entries[0].a, lo = entries.at(-1).a;
  return hi === lo ? yen(hi) : `${lo.toLocaleString()}〜${yen(hi)}`;
}

function render() {
  drawBoxes();
  const done = E.boxes.filter((b) => !b.pending && b.groups?.length);
  const total = done.reduce((s, b) => s + (groupEntries(b.groups[b.pick])[0]?.a || 0) * (b.count || 1), 0);
  const nCards = done.reduce((s, b) => s + (b.count || 1), 0);
  const unsure = done.filter((b) => !isSure(b)).length;
  $('#scan-sum').innerHTML = done.length
    ? `<b>${nCards}枚</b>${unsure ? `（<span class="unsure-t">要確認 ${unsure}</span>）` : ''}　合計 <b class="total">${yen(total)}</b><div class="note">※同じ絵で種類が違う（未開封など）ものは高いほうで合計</div>`
    : '';
  $('#results').innerHTML = E.boxes.map((b, k) => rowHtml(b, k)).join('');
  $$('#results .row-thumb').forEach((el) => el.replaceWith(thumbOf(E.boxes[+el.dataset.k])));
}

function rowHtml(b, k) {
  if (b.pending) return `<div class="srow" data-k="${k}"><span class="num pending">${k + 1}</span><span class="row-thumb" data-k="${k}"></span><div class="note"><span class="spinner"></span> 判定中…</div></div>`;
  if (!b.groups?.length) return `<div class="srow" data-k="${k}"><span class="num">${k + 1}</span><span class="row-thumb" data-k="${k}"></span><div class="note">見つかりませんでした</div><button class="del" data-del="${k}">消す</button></div>`;
  const g = b.groups[b.pick];
  const entries = groupEntries(g);
  const c0 = entries[0];
  const head = `<button class="srow ${level(b)}" data-k="${k}">
      <span class="num">${k + 1}</span>
      <span class="row-thumb" data-k="${k}"></span>
      <img class="row-ref" src="${imageUrl(g.imgs[0])}" alt="" loading="lazy">
      <div class="row-main">
        <div class="name">${!isSure(b) ? '<span class="tag unsure-t">要確認</span>' : ''}${b.pick ? '<span class="tag">手で選択</span>' : ''}${esc(c0.n)}</div>
        <div class="sub">${esc([c0.m, c0.r].filter(Boolean).join(' / '))}${entries.length > 1 ? `・${entries.length}種類` : ''}${b.partial ? '・一部が隠れたカード' : ''}</div>
      </div>
      <div class="price"><div class="now">${priceText(entries)}</div>${b.count > 1 ? `<div class="cnt">×${b.count}枚</div>` : ''}</div>
    </button>`;
  if (k !== E.open) return head;
  // 開いた行：種類ごとの価格・ほかの候補・消す
  const others = b.groups
    .map((og, n) => {
      if (n === b.pick) return '';
      const oe = groupEntries(og);
      return `<button class="alt" data-k="${k}" data-pick="${n}"><img src="${imageUrl(og.imgs[0])}" alt="" loading="lazy"><div><div class="name">${esc(oe[0].n)}</div><div class="sub">${esc([oe[0].m, oe[0].r].filter(Boolean).join(' / '))}</div><div class="now">${priceText(oe)}</div></div><span class="pick">これにする</span></button>`;
    })
    .join('');
  return `${head}<div class="sdetail">
      ${entries.length > 1 ? '<div class="note">同じ絵で種類が違うカード（未開封・Asia版など）は写真では区別できません。下の値段から選んでください</div>' : ''}
      ${entries.map((c) => itemHtml(c, `<div class="now">${yen(c.a)}</div>`)).join('')}
      ${others ? `<details ${!isSure(b) ? 'open' : ''}><summary class="note">ちがうときは：ほかの候補</summary><div class="alts">${others}</div></details>` : ''}
      <button class="del" data-del="${k}">この枠を消す</button>
    </div>`;
}

/* ---------------- 自動検出 ---------------- */
// 写真の一部 → SIZE×SIZE の RGB（大きく縮めるときは段階的に縮めてギザギザを防ぐ）
function cropRgb(x1, y1, x2, y2) {
  let sx = Math.max(0, x1), sy = Math.max(0, y1);
  let cw = Math.min(E.src.width, x2) - sx, ch = Math.min(E.src.height, y2) - sy;
  let cur = E.src;
  while (cw > SIZE * 2 || ch > SIZE * 2) {
    const nw = Math.max(SIZE, Math.round(cw / 2)), nh = Math.max(SIZE, Math.round(ch / 2));
    const t = document.createElement('canvas');
    t.width = nw;
    t.height = nh;
    const g = t.getContext('2d');
    g.imageSmoothingQuality = 'high';
    g.drawImage(cur, sx, sy, cw, ch, 0, 0, nw, nh);
    cur = t;
    sx = sy = 0;
    cw = nw;
    ch = nh;
  }
  const t = document.createElement('canvas');
  t.width = t.height = SIZE;
  const g = t.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high';
  g.drawImage(cur, sx, sy, cw, ch, 0, 0, SIZE, SIZE);
  const d = g.getImageData(0, 0, SIZE, SIZE).data;
  const rgb = new Uint8Array(SIZE * SIZE * 3);
  for (let i = 0, j = 0; i < d.length; i += 4) {
    rgb[j++] = d[i];
    rgb[j++] = d[i + 1];
    rgb[j++] = d[i + 2];
  }
  return rgb;
}

// 写真 → 640×640（余白つき）にして検出AIにかける
// 写真の (sx, sy, sw, sh) の範囲を検出AIにかける
async function detectTile({ ort, session }, sx, sy, sw, sh) {
  const W = sw, H = sh;
  const scale = Math.min(DET_SIZE / W, DET_SIZE / H);
  const nw = Math.round(W * scale), nh = Math.round(H * scale);
  const padX = Math.floor((DET_SIZE - nw) / 2), padY = Math.floor((DET_SIZE - nh) / 2);
  const c = document.createElement('canvas');
  c.width = c.height = DET_SIZE;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#727272';
  g.fillRect(0, 0, DET_SIZE, DET_SIZE);
  g.imageSmoothingQuality = 'high';
  g.drawImage(E.src, sx, sy, sw, sh, padX, padY, nw, nh);
  const d = g.getImageData(0, 0, DET_SIZE, DET_SIZE).data;
  const n = DET_SIZE * DET_SIZE;
  const x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    x[i] = d[i * 4] / 255;
    x[n + i] = d[i * 4 + 1] / 255;
    x[2 * n + i] = d[i * 4 + 2] / 255;
  }
  const res = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', x, [1, 3, DET_SIZE, DET_SIZE]) });
  const o = res[session.outputNames[0]];
  return decodeYolo(o.data, o.dims[2], { scale, padX, padY }).map((b) => ({ ...b, x1: b.x1 + sx, x2: b.x2 + sx, y1: b.y1 + sy, y2: b.y2 + sy }));
}
const detectBoxes = (det) => detectCards((...r) => detectTile(det, ...r), E.src.width, E.src.height);

const toQuad = (v) => [[v.x1, v.y1], [v.x2, v.y1], [v.x2, v.y2], [v.x1, v.y2]];
const toBox = (v) => ({ x: v.x1, y: v.y1, w: v.x2 - v.x1, h: v.y2 - v.y1 });

async function autoDetect() {
  const run = ++E.run;
  const msg = (t) => ($('#scan-msg').innerHTML = t);
  try {
    msg('<span class="spinner"></span> カードを探す準備中…');
    const det = await loadDetector();
    if (run !== E.run) return;
    msg('<span class="spinner"></span> カードを探しています…');
    await new Promise((r) => setTimeout(r, 30));
    const boxes = await detectBoxes(det);
    const regions = visibleRegions(boxes, E.src.width, E.src.height);
    // 判定する前に枠だけ先に出す
    E.boxes = [...regions.map((r) => ({ quad: toQuad(r.vis), box: toBox(r.vis), pending: true, pick: 0, sim: 0 })), ...E.boxes.filter((b) => b.manual)];
    render();
    msg(`<span class="spinner"></span> ${boxes.length}枚見つけました。画像認識の準備中…`);
    const [{ extract, device }, idx] = await Promise.all([loadModel(), loadIndex()]);
    P.idxNow = idx;
    const t0 = performance.now();
    const cards = await analyzeCards(regions, idx, { crop: cropRgb, extract }, (k, n) => msg(`<span class="spinner"></span> 判定中… ${k} / ${n}`));
    if (run !== E.run) return;
    showAuto(cards);
    const sec = ((performance.now() - t0) / 1000).toFixed(1);
    const shown = E.boxes.filter((b) => !b.manual);
    const nUnsure = shown.filter((b) => !b.pending && !isSure(b)).length;
    msg(
      shown.length
        ? `${cards.length}枚見つけました（${sec}秒・${device}）。${nUnsure ? '黄色の枠は確かめてください。' : ''}見落としは「＋ 囲んで追加」で足せます`
        : '⚠️ カードが見つかりませんでした。もう少し近づくか、正面から撮ってください。「＋ 囲んで追加」で手で囲むこともできます',
    );
  } catch (e) {
    console.error(e);
    msg(`⚠️ ${esc(e.message)}。「＋ 囲んで追加」で手で囲んでください`);
  }
}

// 判定結果を一覧にする。右隣と同じカード（重ねて置かれた同じカード）は1行にまとめて枚数を数える
function showAuto(cards) {
  const manual = E.boxes.filter((b) => b.manual);
  const rows = cards
    .map((c, i) => ({ c, i }))
    // 縦に3割も見えていない細い切れはしは、カードではないことが多いので外す
    .filter(({ c }) => c.root == null && c.matches && c.fy >= 0.3);
  const ordered = readingOrder(rows.map(({ c, i }) => ({ box: toBox(c.vis), c, i })));
  E.boxes = [
    ...ordered.map(({ c, i }) => {
      const copies = cards.filter((x) => x.root === i);
      return {
        quad: toQuad(c.vis),
        box: toBox(c.vis),
        extra: copies.map((x) => toQuad(x.vis)),
        count: 1 + copies.length,
        partial: c.fx < 0.9 || c.fy < 0.9,
        groups: c.sim >= MIN_SIM ? groupMatches(c.matches, S.byImg, P.idxNow) : [],
        pick: 0,
        sim: c.sim,
      };
    }),
    ...manual,
  ];
  E.open = -1;
  render();
}

/* ---------------- 手で囲んで追加 ---------------- */
function toImg(ev) {
  const r = $('#photo').getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(E.src.width, ((ev.clientX - r.left) / r.width) * E.src.width)),
    y: Math.max(0, Math.min(E.src.height, ((ev.clientY - r.top) / r.height) * E.src.height)),
    scale: E.src.width / r.width,
  };
}
const rect = (a, b) => ({ x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.abs(a.x - b.x), h: Math.abs(a.y - b.y) });

async function addManual(r) {
  const quad = [[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]];
  const b = { quad, box: r, pending: true, manual: true, pick: 0, sim: 0, count: 1 };
  E.boxes.push(b);
  render();
  try {
    const [{ extract }, idx] = await Promise.all([loadModel(), loadIndex()]);
    // 縦横比から、カード全体を囲んだのか一部（上だけなど）を囲んだのかを見て、見本の版を選ぶ
    const fy = Math.min(1, r.h / r.w / (88 / 63));
    const views = viewsFor(1, fy > 0.85 ? 1 : fy);
    // 囲み方のずれに強くするため、少し内側を切ったものでも調べる
    const dx = r.w * 0.04, dy = r.h * 0.04;
    const q1 = await extract(cropRgb(r.x, r.y, r.x + r.w, r.y + r.h));
    const q2 = await extract(cropRgb(r.x + dx, r.y + dy, r.x + r.w - dx, r.y + r.h - dy));
    const m = topMatches(idx, [q1.code, q2.code], views);
    Object.assign(b, { pending: false, sim: m[0].sim, groups: groupMatches(m, S.byImg, idx) });
  } catch (e) {
    Object.assign(b, { pending: false, groups: [] });
  }
  E.open = E.boxes.indexOf(b);
  render();
}

function bindStage() {
  const el = $('#stage-inner');
  let start = null;
  el.addEventListener('pointerdown', (ev) => {
    if (E.mode !== 'select') return;
    el.setPointerCapture(ev.pointerId);
    start = toImg(ev);
    ev.preventDefault();
  });
  el.addEventListener('pointermove', (ev) => {
    if (start) drawBoxes(rect(start, toImg(ev)));
  });
  el.addEventListener('pointerup', (ev) => {
    if (!start) return;
    const p = toImg(ev);
    const r = rect(start, p);
    const s = start;
    start = null;
    if (r.w < 12 * s.scale || r.h < 12 * s.scale) return tapAt(p);
    setMode('pan');
    addManual(r);
  });
  el.addEventListener('pointercancel', () => ((start = null), drawBoxes()));
  // 見る モードでのタップ：その枠の結果を開く
  el.addEventListener('click', (ev) => {
    if (E.mode === 'pan') tapAt(toImg(ev));
  });
}
function tapAt(p) {
  const inQ = (q) => p.x >= q[0][0] && p.x <= q[2][0] && p.y >= q[0][1] && p.y <= q[2][1];
  const k = E.boxes.findIndex((b) => inQ(b.quad) || (b.extra || []).some(inQ));
  if (k < 0) return drawBoxes();
  E.open = k;
  render();
  document.querySelector(`#results [data-k="${k}"]`)?.scrollIntoView({ block: 'center', behavior: 'smooth' });
}

/* ---------------- ボタン ---------------- */
function bindUi() {
  $('#cam-open').addEventListener('click', openCamera);
  $('#cam-close').addEventListener('click', closeCamera);
  $('#shutter').addEventListener('click', shoot);
  $('#file').addEventListener('change', (ev) => {
    const f = ev.target.files?.[0];
    ev.target.value = '';
    if (f) fromFile(f);
  });
  $('#retake').addEventListener('click', () => {
    E.run++;
    $('#edit').hidden = true;
    $('#scan-start').hidden = false;
  });
  $('#mode').addEventListener('click', (ev) => ev.target.dataset.v && setMode(ev.target.dataset.v));
  $('#zoom').addEventListener('click', (ev) => ev.target.dataset.v && setZoom(+ev.target.dataset.v));
  $('#results').addEventListener('click', (ev) => {
    const del = ev.target.closest('[data-del]');
    if (del) {
      E.boxes.splice(+del.dataset.del, 1);
      E.open = -1;
      return render();
    }
    const alt = ev.target.closest('[data-pick]');
    if (alt) {
      E.boxes[+alt.dataset.k].pick = +alt.dataset.pick;
      return render();
    }
    if (ev.target.closest('.sdetail')) return; // 中のカード行は app.js が詳細を開く
    const row = ev.target.closest('.srow');
    if (row) {
      const k = +row.dataset.k;
      E.open = E.open === k ? -1 : k;
      render();
    }
  });
  bindStage();
}
