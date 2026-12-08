// 答え合わせページ：写真の切り抜きごとに正しいカードを選んでもらい、結果をコピーしてチャットに貼ってもらう
import { imageUrl } from './lib/feature.js';

const PHOTOS = ['p0', 'p1', 'p2', 'p3', 'p4'];
const KEY = 'check-answers-v1';
const ans = JSON.parse(localStorage.getItem(KEY) || '{}');
const save = () => localStorage.setItem(KEY, JSON.stringify(ans));
const $ = (s) => document.querySelector(s);

const [cardsData, ...sets] = await Promise.all([
  fetch(`data/cards.json?v=${Date.now()}`).then((r) => r.json()),
  ...PHOTOS.map((p) => fetch(`check/${p}.json`).then((r) => r.json())),
]);
const byImg = new Map();
for (const c of cardsData.cards) if (c.i != null && !byImg.has(c.i)) byImg.set(c.i, c);
const imgs = [...byImg.values()];
const label = (i) => { const c = byImg.get(i); return c ? `${c.n} ${c.m} ${c.r}` : `#${i}`; };
// ひらがな→カタカナ、全角半角・記号のちがいを無視
const norm = (s) => (s || '').normalize('NFKC').toLowerCase()
  .replace(/[\u3041-\u3096]/g, (ch) => String.fromCharCode(ch.charCodeAt(0) + 0x60))
  .replace(/[・･\s\-ー!！.。・'’"“”()（）\[\]［］]/g, '');
const hay = new Map();
for (const c of byImg.values()) hay.set(c.i, norm([c.n, c.m, c.r, c.x, c.p, c.e].join(' ')));

let cur = 0, hideDone = true, onlyX = false;

function progress() {
  const all = sets.flat(), n = all.filter((it) => ans[it.id] != null).length;
  $('#prog').textContent = `済み ${n} / ${all.length}`;
  [...$('#photos').children].forEach((b, k) => {
    const s = sets[k], d = s.filter((it) => ans[it.id] != null).length;
    b.textContent = `写真${k + 1}（${d}/${s.length}）`;
    b.classList.toggle('on', k === cur);
  });
}

function candButton(it, img) {
  const b = document.createElement('button');
  b.className = 'cand' + (ans[it.id] === img ? ' sel' : '');
  b.innerHTML = `<img loading="lazy" src="${imageUrl(img)}" alt=""><span></span>`;
  b.querySelector('span').textContent = label(img);
  b.onclick = () => choose(it, img);
  return b;
}

function choose(it, v) {
  ans[it.id] = v; save();
  render(it.id);
}

function itemEl(it) {
  const el = document.createElement('div');
  const a = ans[it.id];
  el.className = 'item' + (a != null ? ' done' : '');
  el.id = `it-${it.id}`;
  el.innerHTML = `<div class="head"><img loading="lazy" src="check/${it.crop}" alt=""><div class="info"><div>${it.id}</div><div class="ans"></div></div></div>
    <div class="cands"></div>
    <div class="tools"><button class="find">🔍 さがす</button><button class="none">✕ カードじゃない／わからない</button>${a != null ? '' : ''}</div>
    <div class="search"><input placeholder="名前か型番（例：ナミ、OP01-016）"><div class="cands res"></div></div>`;
  const ansEl = el.querySelector('.ans');
  if (a === 'x') { ansEl.textContent = '✕ カードじゃない／わからない'; ansEl.classList.add('x'); }
  else if (a != null) ansEl.textContent = `✔ ${label(a)}`;
  if (a != null) {
    const redo = document.createElement('button');
    redo.textContent = 'やりなおす'; redo.style.marginTop = '6px';
    redo.onclick = () => { delete ans[it.id]; save(); render(it.id); };
    el.querySelector('.info').append(redo);
  }
  const cands = el.querySelector('.cands');
  it.cands.forEach((img) => cands.append(candButton(it, img)));
  el.querySelector('.none').onclick = () => choose(it, 'x');
  const search = el.querySelector('.search'), input = search.querySelector('input'), res = search.querySelector('.res');
  el.querySelector('.find').onclick = () => { search.classList.toggle('open'); input.focus(); };
  input.oninput = () => {
    // スペースで区切った言葉が全部入っているカード（例：「ルフィ パラレル」「ナミ op01」）
    const words = input.value.split(/[\s　]+/).map(norm).filter(Boolean); res.innerHTML = '';
    if (!words.length) return;
    const hit = imgs.filter((c) => words.every((w) => hay.get(c.i).includes(w)));
    const info = document.createElement('div');
    info.style.cssText = 'grid-column:1/-1;font-size:12px;color:var(--dim)';
    info.textContent = hit.length > 120 ? `${hit.length}件（多いので最初の120件。スペースで言葉を足すとしぼれます）` : `${hit.length}件`;
    res.append(info);
    hit.slice(0, 120).forEach((c) => res.append(candButton(it, c.i)));
  };
  return el;
}

function render(changedId) {
  if (changedId) {
    const old = document.getElementById(`it-${changedId}`);
    const it = sets[cur].find((x) => x.id === changedId);
    if (old && it) {
      const nu = itemEl(it);
      old.replaceWith(nu);
      if (!onlyX && hideDone && ans[changedId] != null) nu.hidden = true;
    }
    progress();
    return;
  }
  const list = $('#list'); list.innerHTML = '';
  for (const it of sets[cur]) {
    const el = itemEl(it);
    if (onlyX) el.hidden = ans[it.id] !== 'x';
    else if (hideDone && ans[it.id] != null) el.hidden = true;
    list.append(el);
  }
  progress();
}

PHOTOS.forEach((p, k) => {
  const b = document.createElement('button');
  b.onclick = () => { cur = k; render(); scrollTo(0, 0); };
  $('#photos').append(b);
});
$('#hideDone').onclick = (e) => { hideDone = !hideDone; e.target.classList.toggle('on', hideDone); render(); };
$('#onlyX').onclick = (e) => { onlyX = !onlyX; e.target.classList.toggle('on', onlyX); render(); };
$('#copy').onclick = async () => {
  const text = 'ANS1 ' + Object.entries(ans).map(([k, v]) => `${k}:${v}`).join(',');
  const out = $('#out'); out.hidden = false; out.value = text;
  try { await navigator.clipboard.writeText(text); $('#copy').textContent = 'コピーしました'; }
  catch { scrollTo(0, 0); out.select(); $('#copy').textContent = '下の文字を全部コピーしてね'; }
  setTimeout(() => { $('#copy').textContent = '結果をコピー'; }, 3000);
};
render();
