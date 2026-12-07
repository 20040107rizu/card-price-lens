// スキャン：カメラ（無音）→ 写真の上でカードを囲む → ブラウザの中で特徴を計算して近いカードを探す
import { createExtractor, imageUrl, SIZE, FEATURE_VERSION, QSCALE } from './lib/feature.js';
import { openDetail, itemHtml, yen, esc } from './app.js';

const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.5';
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

let S; // app.js のデータ
let ready = false;
let extractorP = null;
let indexP = null;

export function prepare(state) {
  S = state;
  if (ready) return;
  ready = true;
  bindUi();
}

/* ---------------- モデルと見本データ ---------------- */
function setModelState(html) {
  $('#model-state').innerHTML = html;
}
function loadModel() {
  if (extractorP) return extractorP;
  extractorP = (async () => {
    setModelState('<span class="spinner"></span> 画像認識の準備中…（初回だけ約90MBダウンロード。Wi-Fi のときにどうぞ）');
    const T = await import(TRANSFORMERS_URL);
    T.env.allowLocalModels = false;
    const files = {};
    const ex = await createExtractor(T, {
      progress_callback: (p) => {
        if (p.status === 'progress' && p.total) {
          files[p.file] = [p.loaded, p.total];
          const [l, t] = Object.values(files).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
          setModelState(`<span class="spinner"></span> 画像認識の準備中… ${Math.round((l / t) * 100)}%`);
        }
      },
    });
    setModelState('✅ 画像認識の準備ができました');
    return ex;
  })().catch((e) => {
    extractorP = null;
    setModelState(`⚠️ 画像認識の準備に失敗しました：${esc(e.message)}`);
    throw e;
  });
  return extractorP;
}
function loadIndex() {
  if (indexP) return indexP;
  indexP = (async () => {
    const [meta, bin] = await Promise.all([
      fetch(`data/emb.json?v=${S.fetchedAt}`).then((r) => r.json()),
      fetch(`data/emb.bin?v=${S.fetchedAt}`).then((r) => r.arrayBuffer()),
    ]);
    if (meta.version !== FEATURE_VERSION) throw new Error('見本データの形式が古いです。ページを再読みこみしてください');
    return { ...meta, views: meta.views || 1, vec: new Int8Array(bin) };
  })().catch((e) => {
    indexP = null;
    throw e;
  });
  return indexP;
}

/* ---------------- カメラ（シャッター音なし） ---------------- */
let stream = null;
async function openCamera() {
  loadModel().catch(() => {});
  loadIndex().catch(() => {});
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
  // 対応している端末ではズーム（光学/デジタル）を使えるようにする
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
  loadModel().catch(() => {});
  loadIndex().catch(() => {});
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

/* ---------------- 写真の上で囲む ---------------- */
const E = { src: null, boxes: [], active: -1, mode: 'select', zoom: 1 };
function startEdit(canvas) {
  E.src = canvas;
  E.boxes = [];
  E.active = -1;
  const p = $('#photo');
  p.width = canvas.width;
  p.height = canvas.height;
  p.getContext('2d').drawImage(canvas, 0, 0);
  $('#scan-start').hidden = true;
  $('#edit').hidden = false;
  window.scrollTo(0, 0);
  setZoom(1);
  setMode('select');
  drawBoxes();
  $('#results').innerHTML = '';
  $('#scan-msg').textContent = 'カードを1枚ずつ、指でなぞって四角く囲んでください（小さいときは 2× / 4× で拡大）';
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
  if (z > 1) setMode(E.mode); // そのまま
}
function drawBoxes(temp) {
  const W = E.src.width, H = E.src.height;
  const html = E.boxes
    .map((b, k) => `<div class="box ${k === E.active ? 'active' : ''}" style="left:${(b.x / W) * 100}%;top:${(b.y / H) * 100}%;width:${(b.w / W) * 100}%;height:${(b.h / H) * 100}%"><b>${k + 1}</b></div>`)
    .join('');
  const t = temp ? `<div class="box drawing" style="left:${(temp.x / W) * 100}%;top:${(temp.y / H) * 100}%;width:${(temp.w / W) * 100}%;height:${(temp.h / H) * 100}%"></div>` : '';
  $('#boxes').innerHTML = html + t;
}
function toImg(ev) {
  const r = $('#photo').getBoundingClientRect();
  return {
    x: Math.max(0, Math.min(E.src.width, ((ev.clientX - r.left) / r.width) * E.src.width)),
    y: Math.max(0, Math.min(E.src.height, ((ev.clientY - r.top) / r.height) * E.src.height)),
    scale: E.src.width / r.width,
  };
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
    if (!start) return;
    const p = toImg(ev);
    drawBoxes(rect(start, p));
  });
  const end = (ev) => {
    if (!start) return;
    const p = toImg(ev);
    const r = rect(start, p);
    const s = start;
    start = null;
    if (r.w < 12 * s.scale || r.h < 12 * s.scale) {
      // タップ：既存の枠を選びなおす
      const k = E.boxes.findIndex((b) => p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h);
      if (k >= 0) {
        E.active = k;
        drawBoxes();
        showResults(k);
      } else drawBoxes();
      return;
    }
    E.boxes.push({ ...r, result: null });
    E.active = E.boxes.length - 1;
    drawBoxes();
    runMatch(E.active);
  };
  el.addEventListener('pointerup', end);
  el.addEventListener('pointercancel', () => ((start = null), drawBoxes()));
}
const rect = (a, b) => ({ x: Math.min(a.x, b.x), y: Math.min(a.y, b.y), w: Math.abs(a.x - b.x), h: Math.abs(a.y - b.y) });

/* ---------------- 照らし合わせ ---------------- */
// 囲んだ範囲 → SIZE×SIZE の RGB（大きく縮めるときは段階的に縮めてギザギザを防ぐ）
function cropRgb(b, inset = 0) {
  const dx = b.w * inset, dy = b.h * inset;
  let sx = b.x + dx, sy = b.y + dy, sw = b.w - 2 * dx, sh = b.h - 2 * dy;
  let cur = E.src;
  let cw = sw, ch = sh;
  while (cw > SIZE * 2 || ch > SIZE * 2) {
    const nw = Math.max(SIZE, Math.round(cw / 2)), nh = Math.max(SIZE, Math.round(ch / 2));
    const t = document.createElement('canvas');
    t.width = nw;
    t.height = nh;
    const g = t.getContext('2d');
    g.imageSmoothingQuality = 'high';
    g.drawImage(cur, sx, sy, cw, ch, 0, 0, nw, nh);
    cur = t;
    sx = 0;
    sy = 0;
    cw = nw;
    ch = nh;
  }
  const t = document.createElement('canvas');
  t.width = SIZE;
  t.height = SIZE;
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

async function runMatch(k) {
  const b = E.boxes[k];
  showResults(k, '<span class="spinner"></span> 探しています…');
  try {
    const [extract, idx] = await Promise.all([loadModel(), loadIndex()]);
    // 囲み方のずれに強くするため、少し内側を切ったものでも調べて合計する
    const qs = [];
    for (const inset of [0, 0.04]) qs.push(await extract(cropRgb(b, inset)));
    const { dim, views, ids, vec } = idx;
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
    const order = [...scores.keys()].sort((a, c) => scores[c] - scores[a]).slice(0, 16);
    // 同じ絵で「未開封／開封／Asia」だけが違うカードは写真では区別できないので、1つの候補にまとめる
    const groups = [];
    for (const n of order) {
      const img = ids[n], sim = scores[n] / QSCALE;
      const c0 = (S.byImg.get(img) || [])[0];
      if (!c0) continue;
      const g = groups.find((g) => g.key === `${c0.n}|${c0.m}` && g.sim - sim < 0.03);
      if (g) g.imgs.push(img);
      else groups.push({ key: `${c0.n}|${c0.m}`, sim, imgs: [img] });
      if (groups.length >= 7) break;
    }
    b.result = groups;
    b.gap = groups.length > 1 ? groups[0].sim - groups[1].sim : 1;
    console.debug('match', JSON.stringify(groups.slice(0, 3)), b.gap);
    if (E.active === k) showResults(k);
  } catch (e) {
    showResults(k, `⚠️ ${esc(e.message)}`);
  }
}

function showResults(k, msg) {
  const b = E.boxes[k];
  const thumb = document.createElement('canvas');
  thumb.width = 92;
  thumb.height = 128;
  thumb.getContext('2d').drawImage(E.src, b.x, b.y, b.w, b.h, 0, 0, 92, 128);
  let html = '';
  if (msg) html = `<div class="note center">${msg}</div>`;
  else if (b.result) {
    html = b.result
      .map((g, n) => {
        const entries = g.imgs.flatMap((i) => S.byImg.get(i) || []).sort((a, c) => c.a - a.a);
        const c0 = entries[0];
        const shown = new Set(g.imgs);
        const sameModel = (S.byModel.get(c0.m) || []).filter((x) => !shown.has(x.i)).sort((a, c) => c.a - a.a);
        return `<div class="cand ${n === 0 ? 'rank1' : ''}">
          <div class="cand-top">
            <img src="${imageUrl(g.imgs[0])}" alt="" loading="lazy">
            <div>
              <div class="score">${n === 0 ? '🎯 いちばん近い' : `候補${n + 1}`}</div>
              <div class="name"><b>${esc(c0.n)}</b></div>
              <div class="note">${esc([c0.m, c0.r].filter(Boolean).join(' / '))}${entries.length > 1 ? `　・同じ絵で${entries.length}種類（未開封など、写真では区別できません）` : ''}</div>
              ${entries.map((c) => itemHtml(c, `<div class="now">${yen(c.a)}</div>`)).join('')}
            </div>
          </div>
          ${n === 0 && sameModel.length ? `<details><summary class="note">同じ型番のほかの絵柄・種類（${sameModel.length}）</summary>${sameModel.map((c) => itemHtml(c, `<div class="now">${yen(c.a)}</div>`)).join('')}</details>` : ''}
        </div>`;
      })
      .join('');
    if (b.result[0].sim < 0.55) html = `<div class="note center">⚠️ はっきりしません。枠をカードぴったりに囲みなおすか、2×/4× で拡大・近づいて撮りなおすと当たりやすくなります</div>` + html;
    else if (b.gap < 0.02) html = `<div class="note center">⚠️ 似ている候補が多いです。上から順に絵を見くらべてください</div>` + html;
  }
  $('#results').innerHTML = `<div class="res-h"><span id="thumb"></span><div><b>${k + 1}枚目</b><div class="note">ほかのカードも続けて囲めます。枠をタップすると結果を出しなおします</div></div></div>${html}`;
  $('#thumb').replaceWith(thumb);
  $('#scan-msg').textContent = '';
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
    $('#edit').hidden = true;
    $('#scan-start').hidden = false;
  });
  $('#mode').addEventListener('click', (ev) => ev.target.dataset.v && setMode(ev.target.dataset.v));
  $('#zoom').addEventListener('click', (ev) => ev.target.dataset.v && setZoom(+ev.target.dataset.v));
  bindStage();
  // 画面を開いた時点で裏で準備を始めておく（店で待たないように）
  loadModel().catch(() => {});
  loadIndex().catch(() => {});
}

export { openDetail };
