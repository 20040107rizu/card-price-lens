// スキャン：カメラ（無音）で撮る → 写っているカードを自動で全部見つけて判定 → 一覧と合計を出す
// 画像認識はすべてスマホのブラウザの中で動く（写真はどこにも送らない）。
import { createExtractor, imageUrl, SIZE, FEATURE_VERSION, QSCALE, selftestRgb } from './lib/feature.js';
import { findCardQuads, warpQuad, pickDetections, readingOrder, cvReady, iou } from './lib/detect.js';
import { topMatches, groupMatches } from './lib/match.js';
import { itemHtml, yen, esc } from './app.js';

const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5';
const OPENCV_URL = 'https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.12.0-release.1/dist/opencv.js';
const MIN_SIM = 0.68; // これより似ていないものはカードとみなさない（POP・値札などを落とす）
const SURE_SIM = 0.8; // これ以上なら自信あり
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
const progress = { model: 0, cv: 0 };
function setModelState(html) {
  $('#model-state').innerHTML = html;
}
function showPrep() {
  const parts = [];
  if (progress.model < 1) parts.push(`画像認識 ${Math.round(progress.model * 100)}%`);
  if (progress.cv < 1) parts.push(`カード検出 ${Math.round(progress.cv * 100)}%`);
  setModelState(parts.length ? `<span class="spinner"></span> 準備中… ${parts.join('・')}（初回だけ合計約100MB。Wi-Fi のときにどうぞ）` : '✅ 準備ができました');
}

function loadIndex() {
  return (P.index ||= (async () => {
    const [meta, bin] = await Promise.all([
      fetch(`data/emb.json?v=${S.fetchedAt}`).then((r) => r.json()),
      fetch(`data/emb.bin?v=${S.fetchedAt}`).then((r) => r.arrayBuffer()),
    ]);
    if (meta.version !== FEATURE_VERSION) throw new Error('見本データの形式が古いです。ページを再読みこみしてください');
    return { ...meta, views: meta.views || 1, vec: new Int8Array(bin) };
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
    const idx = await loadIndex();
    // GPU が使えれば速い。ただし端末によって結果がおかしくなることがあるので、決まった模様で答え合わせする
    // 先に GPU があるか確かめる（ないのに試すと、そのあと CPU でも動かなくなることがある）
    const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
    if (adapter) {
      try {
        const ex = await createExtractor(T, { device: 'webgpu', progress_callback });
        if (idx.selftest && cosine(await ex(selftestRgb()), idx.selftest) > 0.98) {
          progress.model = 1;
          showPrep();
          return { extract: ex, device: 'GPU' };
        }
        console.warn('WebGPU の結果が合わないので CPU で計算する');
      } catch (e) {
        console.warn('WebGPU が使えない', e);
      }
    }
    const ex = await createExtractor(T, { progress_callback });
    progress.model = 1;
    showPrep();
    return { extract: ex, device: 'CPU' };
  })().catch((e) => {
    P.model = null;
    setModelState(`⚠️ 画像認識の準備に失敗しました：${esc(e.message)}`);
    throw e;
  }));
}
function cosine(v, q8) {
  let s = 0, n = 0;
  for (let i = 0; i < v.length; i++) ((s += v[i] * q8[i]), (n += q8[i] * q8[i]));
  return s / Math.sqrt(n);
}

// 注意：cv は then を持つので、Promise の結果にそのまま渡すと無限ループになる。必ず { cv } に包む
function loadCvBox() {
  return (P.cv ||= new Promise((resolve, reject) => {
    if (window.cv?.Mat) return resolve({ cv: window.cv });
    const s = document.createElement('script');
    s.src = OPENCV_URL;
    s.async = true;
    s.onload = async () => {
      const box = await cvReady(window.cv);
      progress.cv = 1;
      showPrep();
      resolve(box);
    };
    s.onerror = () => reject(new Error('OpenCV を読みこめませんでした'));
    progress.cv = 0.01;
    showPrep();
    document.head.appendChild(s);
  }).catch((e) => {
    P.cv = null;
    setModelState(`⚠️ カード検出の準備に失敗しました：${esc(e.message)}`);
    throw e;
  }));
}
// 一度に全部読むとメモリが足りなくなる端末があるので、順番に読む
let warm = null;
function warmUp() {
  return (warm ||= loadCvBox()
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
const E = { src: null, mat: null, boxes: [], open: -1, mode: 'pan', zoom: 1, run: 0 };

function startEdit(canvas) {
  E.src = canvas;
  E.mat?.delete();
  E.mat = null;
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

const level = (b) => (b.pending ? 'pending' : b.sim >= SURE_SIM ? 'sure' : 'unsure');

function drawBoxes(temp) {
  const W = E.src.width;
  const fs = Math.max(14, W / 80);
  let svg = E.boxes
    .map((b, k) => {
      const pts = b.quad.map((p) => p.join(',')).join(' ');
      const [lx, ly] = b.quad[0];
      return `<g class="det ${level(b)} ${k === E.open ? 'open' : ''}" data-k="${k}">
        <polygon points="${pts}" style="stroke-width:${fs / 5}"/>
        <rect x="${lx}" y="${ly - fs * 1.25}" width="${fs * (String(k + 1).length * 0.65 + 0.7)}" height="${fs * 1.25}" rx="${fs / 5}"/>
        <text x="${lx + fs * 0.35}" y="${ly - fs * 0.28}" style="font-size:${fs}px">${k + 1}</text>
      </g>`;
    })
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
  const total = done.reduce((s, b) => s + (groupEntries(b.groups[b.pick])[0]?.a || 0), 0);
  const unsure = done.filter((b) => b.sim < SURE_SIM).length;
  $('#scan-sum').innerHTML = done.length
    ? `<b>${done.length}枚</b>${unsure ? `（<span class="unsure-t">要確認 ${unsure}</span>）` : ''}　合計 <b class="total">${yen(total)}</b><div class="note">※同じ絵で種類が違う（未開封など）ものは高いほうで合計</div>`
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
        <div class="name">${b.sim < SURE_SIM ? '<span class="tag unsure-t">要確認</span>' : ''}${b.pick ? '<span class="tag">手で選択</span>' : ''}${esc(c0.n)}</div>
        <div class="sub">${esc([c0.m, c0.r].filter(Boolean).join(' / '))}${entries.length > 1 ? `・${entries.length}種類` : ''}</div>
      </div>
      <div class="price"><div class="now">${priceText(entries)}</div></div>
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
      ${others ? `<details ${b.sim < SURE_SIM ? 'open' : ''}><summary class="note">ちがうときは：ほかの候補</summary><div class="alts">${others}</div></details>` : ''}
      <button class="del" data-del="${k}">この枠を消す</button>
    </div>`;
}

/* ---------------- 自動検出 ---------------- */
async function autoDetect() {
  const run = ++E.run;
  const msg = (t) => ($('#scan-msg').innerHTML = t);
  try {
    msg('<span class="spinner"></span> カードを探す準備中…');
    const { cv } = await loadCvBox();
    if (run !== E.run) return;
    msg('<span class="spinner"></span> カードを探しています…');
    await new Promise((r) => setTimeout(r, 30));
    const img = E.src.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, E.src.width, E.src.height);
    E.mat = cv.matFromImageData(img);
    const cands = findCardQuads(cv, img);
    msg(`<span class="spinner"></span> カードらしい形が ${cands.length} 個。画像認識の準備中…`);
    const [{ extract, device }, idx] = await Promise.all([loadModel(), loadIndex()]);
    P.idxNow = idx;
    // 1つずつ見本と照らし合わせ、カードと判定できたものから順に画面に出す
    const scored = [];
    const t0 = performance.now();
    for (const [n, c] of cands.entries()) {
      if (run !== E.run) return;
      // すでに「自信あり」と決まった枠とほぼ重なる候補は飛ばして時間を節約
      if (scored.some((s) => s.sim >= 0.9 && iou(s.box, c.box) > 0.8)) continue;
      const rots = c.landscape ? [90, 270] : [0];
      let best = null;
      for (const r of rots) {
        const m = topMatches(idx, await extract(warpQuad(cv, E.mat, c.quad, SIZE, r)), 16);
        if (!best || m[0].sim > best.sim) best = { ...c, sim: m[0].sim, matches: m, rot: r };
      }
      scored.push(best);
      msg(`<span class="spinner"></span> 判定中… ${n + 1} / ${cands.length}`);
      if (n % 4 === 3) {
        showAuto(scored);
        await new Promise((r) => setTimeout(r, 0));
      }
    }
    showAuto(scored, true);
    const sec = ((performance.now() - t0) / 1000).toFixed(1);
    const nUnsure = E.boxes.filter((b) => b.sim < SURE_SIM).length;
    msg(
      E.boxes.length
        ? `${E.boxes.length}枚見つけました（${sec}秒・${device}）。${nUnsure ? '黄色の枠は確かめてください。' : ''}見落としは「＋ 囲んで追加」で足せます`
        : '⚠️ カードが見つかりませんでした。もう少し近づくか、正面から撮ってください。「＋ 囲んで追加」で手で囲むこともできます',
    );
  } catch (e) {
    console.error(e);
    msg(`⚠️ ${esc(e.message)}。「＋ 囲んで追加」で手で囲んでください`);
  }
}

function showAuto(scored, final = false) {
  const manual = E.boxes.filter((b) => b.manual);
  const dets = readingOrder(pickDetections(scored, { minSim: MIN_SIM }));
  E.boxes = [
    ...dets.map((d) => ({ quad: d.quad, box: d.box, groups: groupMatches(d.matches, S.byImg, P.idxNow), pick: 0, sim: d.sim })),
    ...manual,
  ];
  if (final) E.open = -1;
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
  const b = { quad, box: r, pending: true, manual: true, pick: 0, sim: 0 };
  E.boxes.push(b);
  render();
  try {
    const [{ cv }, { extract }, idx] = await Promise.all([loadCvBox(), loadModel(), loadIndex()]);
    if (!E.mat) E.mat = cv.matFromImageData(E.src.getContext('2d').getImageData(0, 0, E.src.width, E.src.height));
    // 囲み方のずれに強くするため、少し内側を切ったものでも調べる
    const inset = (q, f) => {
      const dx = r.w * f, dy = r.h * f;
      return [[q[0][0] + dx, q[0][1] + dy], [q[1][0] - dx, q[1][1] + dy], [q[2][0] - dx, q[2][1] - dy], [q[3][0] + dx, q[3][1] - dy]];
    };
    const qs = [await extract(warpQuad(cv, E.mat, quad, SIZE)), await extract(warpQuad(cv, E.mat, inset(quad, 0.04), SIZE))];
    const m = topMatches(idx, qs, 16);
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
  const k = E.boxes.findIndex((b) => p.x >= b.box.x && p.x <= b.box.x + b.box.w && p.y >= b.box.y && p.y <= b.box.y + b.box.h);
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
