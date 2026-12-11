// カードラッシュの買取価格を全ページ取得し、前回との差分を記録する。
//   data/cards.json    … 今の全カード（アプリが読む）
//   data/history.json  … カードごとの価格の推移（値段が変わったときだけ追記）
//   data/changes.json  … 値上がり・値下がり・新着・掲載終了のログ（直近 KEEP_DAYS 日）
//   data/meta.json     … 最終取得時刻など
//   data/runs.json     … 取得のたびの記録（時刻・サイトの更新時刻・変化の件数）。更新が多い時間帯を調べる用
import fs from 'node:fs/promises';
import path from 'node:path';

const DATA_DIR = process.env.DATA_DIR || 'data';
const KEEP_DAYS = 30;
const WAIT_MS = 1500; // ページの間をあけてサイトに負担をかけない
const UA = 'Mozilla/5.0 (compatible; card-price-lens/1.0)';

const BASE = 'https://cardrush.media/onepiece/buying_prices';
function pageUrl(page) {
  const q = new URLSearchParams();
  q.set('displayMode', 'リスト');
  q.set('limit', '100');
  q.set('page', String(page));
  q.set('sort[key]', 'amount');
  q.set('sort[order]', 'desc');
  q.append('associations[]', 'ocha_product');
  q.append('to_json_option[except][]', 'original_image_source');
  q.append('to_json_option[except][]', 'created_at');
  q.append('to_json_option[include][ocha_product][only][]', 'id');
  q.append('to_json_option[include][ocha_product][methods][]', 'image_source');
  q.append('display_category[]', '最新弾');
  q.append('display_category[]', '通常弾');
  q.append('is_hot[]', 'true');
  q.append('is_hot[]', 'false');
  return `${BASE}?${q}`;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchPage(page) {
  for (let attempt = 1; ; attempt++) {
    try {
      const res = await fetch(pageUrl(page), { headers: { 'User-Agent': UA, 'Accept-Language': 'ja' } });
      if (!res.ok) {
        const body = (await res.text().catch(() => '')).replace(/\s+/g, ' ').slice(0, 300);
        throw new Error(`HTTP ${res.status} server=${res.headers.get('server')} body=${body}`);
      }
      const html = await res.text();
      const m = html.match(/<script id="__NEXT_DATA__"[^>]*>([\s\S]*?)<\/script>/);
      if (!m) throw new Error('__NEXT_DATA__ が見つからない');
      const pp = JSON.parse(m[1]).props.pageProps;
      if (!Array.isArray(pp.buyingPrices)) throw new Error('buyingPrices がない');
      return pp;
    } catch (e) {
      if (attempt >= 5) throw new Error(`page ${page}: ${e.message}`);
      console.warn(`page ${page} 失敗 (${e.message.slice(0, 60)})、再試行 ${attempt}`);
      // 断られたときは少し長めに待つ（30秒・1分・2分・4分）
      await sleep(30000 * 2 ** (attempt - 1));
    }
  }
}

function slim(x) {
  return {
    id: x.id,
    n: x.name,
    x: x.extra_difference || '',
    r: x.rarity || '',
    m: x.model_number || '',
    e: x.element || '',
    p: x.pack_code || '',
    a: x.amount,
    h: !!x.is_hot,
    c: x.display_category || '',
    u: x.updated_at,
    i: x.onepiece_ocha_product_id ?? x.ocha_product?.id ?? null,
  };
}

async function readJson(file, fallback) {
  try {
    return JSON.parse(await fs.readFile(path.join(DATA_DIR, file), 'utf8'));
  } catch {
    return fallback;
  }
}
async function writeJson(file, obj) {
  await fs.writeFile(path.join(DATA_DIR, file), JSON.stringify(obj));
}

async function main() {
  await fs.mkdir(DATA_DIR, { recursive: true });
  const now = new Date();
  const t = Math.floor(now.getTime() / 1000);

  // 1時間に2回起動するので、前回の取得から MIN_AGE_MIN 分たっていなければ何もしない
  const minAge = +(process.env.MIN_AGE_MIN || 0);
  if (minAge) {
    const m = await readJson('meta.json', {});
    if (m.fetchedAt && t - m.fetchedAt < minAge * 60) {
      console.log(`前回の取得から ${Math.round((t - m.fetchedAt) / 60)} 分なので今回は取りにいかない`);
      return;
    }
  }

  const first = await fetchPage(1);
  const lastPage = first.lastPage;
  const all = [...first.buyingPrices];
  for (let p = 2; p <= lastPage; p++) {
    await sleep(WAIT_MS);
    const pp = await fetchPage(p);
    all.push(...pp.buyingPrices);
  }
  const cards = new Map();
  for (const x of all) cards.set(x.id, slim(x)); // ページ送り中に順位が動いて重複しても1つに
  console.log(`取得 ${all.length} 件 / ${lastPage} ページ → ${cards.size} 種類`);

  const prev = await readJson('cards.json', null);
  const prevMap = new Map((prev?.cards || []).map((c) => [c.id, c]));

  // 取得に失敗して件数が大きく減ったときは「掲載終了」を大量に記録しないよう止める
  if (prevMap.size > 200 && cards.size < prevMap.size * 0.8) {
    throw new Error(`件数が急に減った (${prevMap.size} → ${cards.size})。今回は保存しない`);
  }

  const history = await readJson('history.json', {});
  const changes = await readJson('changes.json', []);
  const events = [];
  const firstRun = prevMap.size === 0;

  // 店が同じカードを新しい番号で登録しなおすことがある（名前・型番・レア・説明・画像が全部同じ）。
  // そのときは「掲載終了＋新着」にせず、同じカードとして続ける（値段が変わっていれば値上がり・値下がり）
  const sameKey = (c) => [c.n, c.m, c.r, c.x, c.i].join('|');
  const goneByKey = new Map();
  for (const old of prevMap.values()) if (!cards.has(old.id)) goneByKey.set(sameKey(old), old);
  for (const c of cards.values()) {
    if (prevMap.has(c.id)) continue;
    const old = goneByKey.get(sameKey(c));
    if (!old) continue;
    goneByKey.delete(sameKey(c));
    prevMap.delete(old.id);
    prevMap.set(c.id, { ...old, id: c.id });
    if (history[old.id]) ((history[c.id] = history[old.id]), delete history[old.id]);
  }

  for (const c of cards.values()) {
    const old = prevMap.get(c.id);
    const h = (history[c.id] ||= []);
    if (!old) {
      if (!firstRun) events.push({ t, id: c.id, k: 'new', to: c.a });
      h.push([t, c.a]);
    } else if (old.a !== c.a) {
      events.push({ t, id: c.id, k: c.a > old.a ? 'up' : 'down', from: old.a, to: c.a });
      h.push([t, c.a]);
    } else if (h.length === 0) {
      h.push([t, c.a]);
    }
  }
  const gone = [];
  for (const old of prevMap.values()) {
    if (!cards.has(old.id)) {
      events.push({ t, id: old.id, k: 'gone', from: old.a });
      gone.push(old);
    }
  }

  // 掲載終了したカードも、変化ログから詳しく見られるように少しのあいだ残しておく
  const retired = (prev?.retired || []).filter((c) => t - c.goneAt < KEEP_DAYS * 86400 && !cards.has(c.id));
  for (const g of gone) retired.push({ ...g, goneAt: t });

  // 前に「掲載終了＋新着」と記録してしまった登録しなおし（同じ時刻・同じ中身）を取り消す
  const newAt = new Map(changes.filter((e) => e.k === 'new').map((e) => [e.id, e.t]));
  const fixed = new Set();
  for (const r of [...retired]) {
    const c = [...cards.values()].find((x) => sameKey(x) === sameKey(r) && newAt.get(x.id) === r.goneAt);
    if (!c) continue;
    fixed.add(r.id).add(c.id);
    retired.splice(retired.indexOf(r), 1);
    if (history[r.id]) ((history[c.id] = [...history[r.id], ...(history[c.id] || [])]), delete history[r.id]);
  }
  if (fixed.size) console.log(`登録しなおしを直した ${fixed.size / 2} 件`);

  const cutoff = t - KEEP_DAYS * 86400;
  const keptChanges = [...changes.filter((e) => e.t >= cutoff && !(fixed.has(e.id) && (e.k === 'new' || e.k === 'gone'))), ...events];

  const sorted = [...cards.values()].sort((a, b) => b.a - a.a);
  await writeJson('cards.json', { fetchedAt: t, siteUpdatedAt: first.updatedAt, cards: sorted, retired });
  await writeJson('history.json', history);
  await writeJson('changes.json', keptChanges);
  const meta = await readJson('meta.json', {});
  await writeJson('meta.json', {
    ...meta,
    fetchedAt: t,
    count: cards.size,
    lastEvents: events.length,
    lastChangeAt: events.length ? t : meta.lastChangeAt ?? null,
  });
  const by = events.reduce((o, e) => ((o[e.k] = (o[e.k] || 0) + 1), o), {});
  const runs = await readJson('runs.json', []);
  runs.push({ t, site: first.updatedAt ?? null, n: events.length, ...by });
  await writeJson('runs.json', runs);
  console.log(`変化 ${events.length} 件`, by);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
