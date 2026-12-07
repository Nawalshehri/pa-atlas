// أطلس أبحاث الإدارة العامة — static, client-side search library
const DIM = 384;
const MODEL_ID = 'Xenova/multilingual-e5-small';
const TF_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const PAGE = 20;
const SEM_POOL = 3000, SEM_CAP = 600; // semantic relevance pool and maximum shown after filtering

const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = n => n.toLocaleString('ar-SA');

let M, P, ABS = null, EMB = null, extractor = null, N = 0;
let semState = 'idle'; // idle | loading | ready | failed
window.__atlasSem = () => semState; // test hook (read-only)
let current = [], shown = 0, lastQuery = '', lastRaw = '';

// ---------------- load ----------------
const V = '20261207k';
async function loadJSON(u){ const r = await fetch(u + '?v=' + V); if(!r.ok) throw new Error(u); return r.json(); }
async function init(){
  [M, P] = await Promise.all([loadJSON('data/meta.json'), loadJSON('data/papers.json')]);
  N = P.t.length;
  $('#stats').textContent = `${fmt(N)} ورقة بحثية · ${fmt(M.journals.length)} مجلة محكّمة · ${M.years[0]}–${M.years[1]}`;
  buildFilters(); buildExamples(); buildTree(); buildJournals(); buildAbout();
  // lazy assets
  loadJSON('data/abstracts.json').then(a => { ABS = a; });
  loadGlossary();
  loadEmb();
  // start downloading the meaning model as soon as the page is ready, so it is usually
  // ready (or nearly) by the time the visitor has typed a question; the search-box focus stays as a fallback
  setTimeout(() => { if (semState === 'idle') ensureModel(); }, 1500);
  route();
}
async function loadEmb(){
  try{
    const r = await fetch('data/emb.bin?v=' + V); const b = await r.arrayBuffer();
    EMB = new Int8Array(b);
  }catch(e){ console.warn('emb', e); }
}
async function ensureModel(){
  if (semState === 'ready' || semState === 'loading' || semState === 'failed') return;
  semState = 'loading'; renderSem(0);
  try{
    const { pipeline, env } = await import(TF_URL);
    env.allowLocalModels = false;
    extractor = await pipeline('feature-extraction', MODEL_ID, {
      dtype: 'q8',
      progress_callback: p => { if (p.status === 'progress' && p.file && p.file.endsWith('.onnx')) renderSem(p.progress); }
    });
    semState = 'ready'; renderSem();
    if (lastQuery) runSearch(lastRaw || lastQuery, true);
  }catch(e){
    console.error(e); semState = 'failed'; renderSem();
  }
}
function renderSem(p){
  const el = $('#semStatus');
  if (semState === 'loading') el.innerHTML = `جارٍ تجهيز البحث بالمعنى (مرة واحدة فقط)… <span class="bar"><i style="width:${Math.round(p||0)}%"></i></span> — النتائج الحالية بالكلمات المفتاحية`;
  else if (semState === 'ready') el.textContent = '✓ البحث بالكلمات المفتاحية وبالمعنى يعمل — اكتب بالعربي أو الإنجليزي';
  else if (semState === 'failed') el.textContent = 'تعذّر تحميل البحث بالمعنى في متصفحك، والنتائج بالكلمات المفتاحية الإنجليزية فقط.';
  else el.textContent = '';
}

// ---------------- filters ----------------
function fillTopics(){
  const sel = $('#fTopic'), a = $('#fGroup').value, keep = sel.value;
  sel.innerHTML = '<option value="">كل الموضوعات</option>';
  M.topics.map((t,i)=>[t,i]).filter(([t]) => a === '' || t.area === +a)
    .sort((x,y) => (M.areaOrder.indexOf(x[0].area) - M.areaOrder.indexOf(y[0].area)) || (y[0].pin - x[0].pin) || (y[0].n - x[0].n))
    .forEach(([t,i]) => sel.add(new Option(t.ar, i)));
  sel.value = [...sel.options].some(o => o.value === keep) ? keep : '';
}
function jName(x){ return `${x.name} (${x.q||'—'})`; }
function syncJournalBox(){ const v = $('#fJ').value; $('#fJq').value = v === '' ? '' : jName(M.journals[+v]); }
function buildFilters(){
  const g = $('#fGroup'); M.areaOrder.forEach(i => g.add(new Option(M.areas[i].ar, i)));
  fillTopics();
  const j = $('#fJ'), dl = $('#jlist');
  M.journals.map((x,i)=>[x,i]).sort((a,b)=>a[0].name.localeCompare(b[0].name)).forEach(([x,i]) => {
    j.add(new Option(jName(x), i));
    const o = document.createElement('option'); o.value = jName(x); dl.appendChild(o);
  });
  const jq = $('#fJq');
  const pickJ = () => {
    const t = jq.value.trim();
    let v = '';
    if (t){
      const low = normAr(t.toLowerCase());
      const hit = M.journals.findIndex(x => jName(x) === t) >= 0 ? M.journals.findIndex(x => jName(x) === t)
        : (() => { const m = M.journals.map((x,i)=>[x,i]).filter(([x]) => normAr(x.name.toLowerCase()).includes(low)); return m.length === 1 ? m[0][1] : -1; })();
      if (hit < 0) return;
      v = String(hit);
    }
    if (v !== '') jq.value = jName(M.journals[+v]);
    if ($('#fJ').value !== v){ $('#fJ').value = v; $('#fJ').dispatchEvent(new Event('change')); }
  };
  jq.addEventListener('change', pickJ);
  jq.addEventListener('input', () => { if (!jq.value.trim() || M.journals.some(x => jName(x) === jq.value)) pickJ(); });
  const y0 = $('#fY0'), y1 = $('#fY1');
  for (let y = M.years[0]; y <= M.years[1]; y++){ y0.add(new Option(y, y)); y1.add(new Option(y, y)); }
  y0.value = M.years[0]; y1.value = M.years[1];
  $('#fGroup').addEventListener('change', fillTopics);
  $('#fClear').addEventListener('click', clearFilters);
  ['#fGroup','#fTopic','#fQ','#fJ','#fY0','#fY1','#fSort','#fOpen','#fCore'].forEach(s => $(s).addEventListener('change', () => {
    if (s === '#fJ' && !lastQuery && currentTopic == null && !current.browse){ const v = $('#fJ').value; if (v !== '') return showJournal(+v); }
    return lastQuery || currentTopic != null || current.journal != null || current.browse ? rerun() : null; }));
}
function clearFilters(){
  for (const id of ['#fGroup','#fQ','#fJ']) $(id).value = '';
  fillTopics(); $('#fTopic').value = ''; $('#fJq').value = '';
  $('#fY0').value = M.years[0]; $('#fY1').value = M.years[1];
  $('#fOpen').checked = false; $('#fCore').checked = false;
  if (current.journal != null) current = {ids: [], score: new Float32Array(N)};
  if (lastQuery) rerun(); else if (current.browse) rerun(); else if (currentTopic != null) rerun();
}
function browseAll(){
  currentTopic = null; lastQuery = '';
  $('#welcome').hidden = true; document.querySelector('.intro').hidden = true;
  $('#topicHits').innerHTML = '';
  const ids = []; for (let i = 0; i < N; i++) ids.push(i);
  current = {ids, score: new Float32Array(N), browse: true};
  rerun();
}
function passes(i){
  const jn = M.journals[P.j[i]];
  const g = $('#fGroup').value, q = $('#fQ').value, j = $('#fJ').value, tp = $('#fTopic').value;
  if (g !== '' && M.topics[P.tp[i]].area !== +g) return false;
  if (tp !== '' && P.tp[i] !== +tp) return false;
  if (q && jn.q !== q) return false;
  if (j !== '' && P.j[i] != +j) return false;
  const y = P.y[i]; if (y < +$('#fY0').value || y > +$('#fY1').value) return false;
  if ($('#fOpen').checked && !P.oa[i]) return false;
  if ($('#fCore').checked && !jn.core) return false;
  return true;
}

// ---------------- search ----------------
const STOP = new Set('the of and in a an to for on with by from at as is are be or its their into how what does do public'.split(' '));
function tokens(s){ return normAr(s.toLowerCase()).replace(/[^\p{L}\p{N}\s-]/gu,' ').split(/\s+/).filter(w => w.length > 2 && !STOP.has(w)); }
let KW = null;
function keywordIndex(){
  if (KW) return KW;
  KW = new Array(N);
  for (let i = 0; i < N; i++) KW[i] = normAr((P.t[i] + ' ' + (P.kw[i]||'')).toLowerCase());
  return KW;
}
function keywordScores(q){
  const toks = tokens(q); const out = new Float32Array(N);
  if (!toks.length) return {out, any:false};
  const idx = keywordIndex(); let any = false;
  for (let i = 0; i < N; i++){
    let s = 0; const t = idx[i];
    for (const w of toks) if (t.includes(w)) s += 1;
    if (s){ out[i] = s / toks.length; any = true; }
  }
  return {out, any};
}
// --- exact-concept matching: phrases found in each paper's title, keywords and abstract ---
let PHI = null;
const GEN = new Set(['management','public','sector','government','governments','organizations','organization','services','service','policy','research','study','analysis','effect','impact','role','agencies','employees']);
let PDF = null;
function phraseDF(){ if (PDF) return PDF; PDF = new Uint32Array(M.phrases.length); for (const ph of P.ph) for (const k of ph) PDF[k]++; return PDF; }
// core term: the most specific word of the question (rarest in the library's titles and keywords,
// e.g. "corruption" in "administrative corruption"). Studies that name it rank above studies that are
// only close in meaning, so a specific term is not drowned by broader neighbours.
const CORE_W = 0.06;
let DFC = new Map();
function stem(w){ return /[\u0600-\u06FF]/.test(w) ? w : w.slice(0, Math.min(w.length, Math.max(5, w.length - 3))); }
function dfOf(st){
  if (DFC.has(st)) return DFC.get(st);
  const idx = keywordIndex(); let n = 0; for (let i = 0; i < N; i++) if (idx[i].includes(st)) n++;
  DFC.set(st, n); return n;
}
let CI = null;
function coreIndex(){  // titles + keywords + open-licence abstracts, built once
  if (CI && CI.abs === !!ABS) return CI;
  const idx = keywordIndex(); CI = new Array(N);
  for (let i = 0; i < N; i++) CI[i] = ABS && ABS[i] ? idx[i] + ' ' + normAr(ABS[i][0].toLowerCase()) : idx[i];
  CI.abs = !!ABS; return CI;
}
function coreBoost(q, en){
  const out = new Float32Array(N);
  const cands = [...new Set([...tokens(en || ''), ...tokens(q)])].map(stem).filter(st => st.length >= 4);
  const scored = cands.map(st => [st, dfOf(st)]).filter(([,d]) => d >= 3 && d <= 0.05 * N).sort((a,b) => a[1] - b[1]);
  if (!scored.length) return out;
  // English core and its Arabic counterpart both count, so Arabic studies are not left out
  const en0 = scored.find(([st]) => !/[\u0600-\u06FF]/.test(st)), ar0 = scored.find(([st]) => /[\u0600-\u06FF]/.test(st));
  const keys = [en0 && en0[0], ar0 && ar0[0]].filter(Boolean);
  const idx = coreIndex();
  for (let i = 0; i < N; i++) if (keys.some(k => idx[i].includes(k))) out[i] = 1;
  return out;
}
function queryPhrases(text){
  if (!PHI){ PHI = new Map(M.phrases.map((p,i) => [p,i])); }
  const df = phraseDF();
  const w = text.toLowerCase().replace(/&/g,' ').match(/[a-z0-9-]+/g) || [];
  // candidate terms; prefer longer, then more common ones (avoids odd joins across synonyms)
  const cand = [];
  for (const n of [3,2,1]) for (let i = 0; i + n <= w.length; i++){
    const k = PHI.get(w.slice(i, i+n).join(' '));
    if (k != null && (n === 1 || df[k] >= 3)) cand.push({i, n, k, s: (n > 1 ? 1e6 * n : 0) - df[k]});
  }
  cand.sort((x,y) => y.s - x.s);
  const used = new Array(w.length).fill(false); const hits = []; const list = [];
  for (const c of cand){
    if (used.slice(c.i, c.i+c.n).some(Boolean)) continue;
    hits.push([c.k, c.n > 1 ? 1 : 0.5]); for (let j = c.i; j < c.i+c.n; j++) used[j] = true;
    if (c.n > 1){ const g = w.slice(c.i, c.i+c.n); if (!GEN.has(g[0]) && !GEN.has(g[g.length-1])) list.push(g.join(' ')); }
  }
  return {hits, list};
}
function phraseBoost(pq){
  const out = new Float32Array(N); if (!pq.hits.length) return out;
  const tot = pq.hits.reduce((s,h) => s + h[1], 0);
  const want = new Map(pq.hits);
  for (let i = 0; i < N; i++){
    const ph = P.ph[i]; if (!ph.length) continue;
    let s = 0; for (const k of ph){ const v = want.get(k); if (v) s += v; }
    if (s) out[i] = s / tot;
  }
  return out;
}

// --- Arabic → English glossary (public administration terms) ---
let GL = null;
const normAr = s => s.replace(/[ً-ْـ]/g,'').replace(/[أإآ]/g,'ا').replace(/ى/g,'ي').replace(/ة/g,'ه');
function canon(w){
  w = normAr(w);
  if (w.length > 4 && w.startsWith('و')) w = w.slice(1);
  if (/^(بال|كال|فال)/.test(w)) w = 'ال' + w.slice(3);
  else if (w.startsWith('لل') && w.length > 4) w = 'ال' + w.slice(2);
  return w;
}
async function loadGlossary(){
  try{
    const g = await loadJSON('data/glossary.json'); GL = new Map();
    for (const [k,v] of Object.entries(g)) GL.set(k.split(/\s+/).map(canon).join(' '), v);
  }catch(e){ GL = new Map(); }
}
function translate(q){
  if (!GL || !/[؀-ۿ]/.test(q)) return '';
  const w = q.split(/\s+/).filter(Boolean).map(canon); const out = [];
  for (let i = 0; i < w.length; ){
    let hit = 0;
    for (let n = Math.min(6, w.length - i); n >= 1; n--){
      const v = GL.get(w.slice(i, i+n).join(' ')); if (v){ out.push(v); hit = n; break; }
    }
    i += hit || 1;
  }
  return out.join(' ');
}
async function embedQuery(q){
  const o = await extractor('query: ' + q, { pooling: 'mean', normalize: true });
  const v = Array.from(o.data);
  const en = translate(q);
  if (!en) return v;
  const o2 = await extractor('query: ' + en, { pooling: 'mean', normalize: true });
  const m = v.map((x,d) => 0.35*x + 0.65*o2.data[d]);
  const nrm = Math.hypot(...m); return m.map(x => x/nrm);
}
function semScores(qv){
  const out = new Float32Array(N);
  for (let i = 0, o = 0; i < N; i++, o += DIM){
    let s = 0; for (let d = 0; d < DIM; d++) s += qv[d] * EMB[o + d];
    out[i] = s;
  }
  return out;
}
function topicMatches(q){
  const ql = q.trim().toLowerCase(); if (ql.length < 3) return [];
  const ar = ql.split(/\s+/).map(canon).filter(w => w.length > 3 && !['العامه','الحكوميه','القطاع','العام','الاداره'].includes(w));
  const en = tokens(ql + ' ' + translate(q)).filter(w => w.length > 4 && !['sector','government','management','administration','service','services'].includes(w));
  return M.topics.map((t,i)=>[t,i]).filter(([t]) => {
    const tar = normAr(t.ar), ten = t.en.toLowerCase();
    return ar.some(w => tar.includes(w)) || en.some(w => ten.includes(w));
  }).slice(0, 6);
}
let currentTopic = null;
// exact phrases: text in "…" “…” or «…» must appear literally (title, keywords, or an open-licence abstract)
const QUOTE_RE = /["“”«»]([^"“”«»]{2,})["“”«»]/g;
function flat(s){ return ' ' + normAr(String(s).toLowerCase()).replace(/[^\p{L}\p{N}]+/gu, ' ').trim() + ' '; }
let FLAT = null;
function exactMatches(phrases){
  if (!FLAT || FLAT.abs !== !!ABS){
    FLAT = new Array(N);
    for (let i = 0; i < N; i++) FLAT[i] = flat(P.t[i] + ' ' + (P.kw[i]||'') + ' ' + (ABS && ABS[i] ? ABS[i][0] : ''));
    FLAT.abs = !!ABS;
  }
  // an Arabic phrase also matches its glossary English equivalent (e.g. «القيادة التحويلية» = "transformational leadership")
  const ps = phrases.map(p => { const alts = [flat(p)]; if (/[\u0600-\u06FF]/.test(p)){ const en = translate(p); if (en) alts.push(flat(en)); } return alts; });
  const out = [];
  for (let i = 0; i < N; i++) if (ps.every(alts => alts.some(a => FLAT[i].includes(a)))) out.push(i);
  return out;
}
async function runSearch(q, silent){
  currentTopic = null;
  const raw = q.trim(); if (!raw) return;
  const exact = [...raw.matchAll(QUOTE_RE)].map(m => m[1].trim()).filter(Boolean);
  q = exact.length ? raw.replace(QUOTE_RE, ' $1 ').replace(/\s+/g, ' ').trim() : raw;
  lastQuery = q; lastRaw = raw;
  $('#welcome').hidden = true; document.querySelector('.intro').hidden = true;
  if (semState === 'idle') ensureModel();
  const en = translate(lastQuery);
  const kw = keywordScores(en ? lastQuery + ' ' + en : lastQuery);
  const pq = queryPhrases(en || lastQuery);
  const pb = phraseBoost(pq);
  const core = coreBoost(lastQuery, en);
  let score;
  if (semState === 'ready' && EMB){
    const qv = await embedQuery(lastQuery);
    const sem = semScores(qv);
    const scale = M.embScale || 127;
    score = new Float32Array(N);
    for (let i = 0; i < N; i++) score[i] = sem[i] / scale + 0.04 * kw.out[i] + 0.12 * pb[i] + CORE_W * core[i] - (P.ha[i] ? 0 : 0.03);
  } else {
    score = kw.out;
    for (let i = 0; i < N; i++){ score[i] += pb[i]; if (score[i]) score[i] += Math.log1p(P.c[i]) * 0.001; }
  }
  let ids = [];
  for (let i = 0; i < N; i++) if (score[i] > 0) ids.push(i);
  ids.sort((a,b) => score[b] - score[a]);
  // semantic mode: keep a wide relevance pool (closest POOL papers in the whole library);
  // filters are applied to this pool first, and only then are the closest CAP results shown (see rerun).
  let exactIds = null;
  if (exact.length){
    exactIds = exactMatches(exact);
    const set = new Set(exactIds);
    ids = exactIds.slice().sort((a,b) => score[b] - score[a]);  // every literal match, ranked by relevance
  } else if (semState === 'ready') ids = ids.slice(0, SEM_POOL);
  current = {ids, score, cap: semState === 'ready' && !exact.length ? SEM_CAP : 0, exact};
  current.phrases = pq.list;
  current.phraseIds = pq.hits.map(h => h[0]);
  current.qEn = (en || lastQuery);
  current.pb = pb; current.core = core;
  // topics
  const cnt = new Map(); for (const i of ids.slice(0, 60)) cnt.set(P.tp[i], (cnt.get(P.tp[i])||0) + 1);
  const th = [...cnt.entries()].filter(([,c]) => c >= 6).sort((x,y) => y[1]-x[1]).slice(0, 4).map(([t]) => [M.topics[t], t]);
  $('#topicHits').innerHTML = th.length ? 'موضوعات ذات صلة: ' + th.map(([t,i]) => `<button class="chip" data-topic="${i}">${esc(t.ar)}</button>`).join('') : '';
  rerun();
}
function rerun(){
  if (currentTopic != null) return showTopic(currentTopic);
  if (!current.ids) return;
  let ids = current.ids.filter(passes);
  const pooled = ids.length;
  if (current.cap && ids.length > current.cap) ids = ids.slice(0, current.cap);
  const s = $('#fSort').value;
  if (s === 'new' || (current.browse && s === 'rel')) ids.sort((a,b) => P.y[b] - P.y[a] || P.c[b] - P.c[a]);
  else if (s === 'cite') ids.sort((a,b) => P.c[b] - P.c[a]);
  current.filtered = ids; shown = 0;
  $('#results').innerHTML = '';
  $('#resInfo').textContent = ids.length
    ? (current.exact && current.exact.length ? `${fmt(ids.length)} دراسة ورد فيها ${current.exact.map(x => '«' + x + '»').join(' و')} حرفياً، مرتبة بحسب الصلة` : current.cap ? (pooled > ids.length ? `أقرب ${fmt(ids.length)} دراسة إلى موضوعك (بالكلمات المفتاحية والمعنى)` : `${fmt(ids.length)} دراسة مرتبطة بموضوعك (بالكلمات المفتاحية والمعنى)`) : `${fmt(ids.length)} دراسة تحتوي كلمات البحث`)
    + (current.phrases && current.phrases.length ? ` — الأوراق التي تتناول «${current.phrases.join('»، «')}» تحديداً تظهر أولاً` : '')
    : (semState === 'loading' ? 'لا نتائج بالكلمات المفتاحية بعد — انتظر اكتمال تجهيز البحث بالمعنى، وستظهر النتائج تلقائياً.' : 'لا توجد نتائج مطابقة للفلاتر المختارة.');
  if (current.browse){
    const parts = [];
    if ($('#fGroup').value !== '') parts.push('مجال «' + M.areas[+$('#fGroup').value].ar + '»');
    if ($('#fTopic').value !== '') parts.push('موضوع «' + M.topics[+$('#fTopic').value].ar + '»');
    if ($('#fJ').value !== '') parts.push('مجلة «' + M.journals[+$('#fJ').value].name + '»');
    $('#resInfo').textContent = ids.length ? `${fmt(ids.length)} دراسة${parts.length ? ' في ' + parts.join(' و') : ' في المكتبة'} — مرتبة ${s === 'cite' ? 'بالأكثر استشهاداً' : 'بالأحدث'}` : 'لا توجد دراسات مطابقة للتصفية المختارة.';
  }
  if (current.journal != null) $('#insights').innerHTML = ''; else renderInsights(current.browse ? ids : trendSet(ids), ids, null);
  showMore();
}
function showMore(){
  const ids = current.filtered || [];
  const frag = ids.slice(shown, shown + PAGE).map(card).join('');
  $('#results').insertAdjacentHTML('beforeend', frag);
  shown += PAGE;
  $('#more').hidden = shown >= ids.length;
}

// ---------------- cards ----------------
function card(i){
  const jn = M.journals[P.j[i]]; const tp = M.topics[P.tp[i]];
  const url = P.doi[i] ? 'https://doi.org/' + P.doi[i] : 'https://openalex.org/' + P.id[i];
  const a = ABS && ABS[i];
  const absHtml = a
    ? `<div class="abs" id="abs${i}">${esc(a[0])}<span class="lic">الملخص منشور بترخيص ${esc(a[1])}</span></div>`
    : '';
  return `<article class="paper">
    <h3 dir="auto"><a href="${url}" target="_blank" rel="noopener">${esc(P.t[i])}</a></h3>
    <div class="meta" dir="auto">${esc(P.au[i])}${P.au[i] ? ' · ' : ''}<i>${esc(jn.name)}</i> · ${P.y[i]}</div>
    <div class="badges">
      ${jn.q ? `<span class="q ${jn.q}" title="تصنيف المجلة في SCImago">${jn.q}</span>` : ''}${jn.arabic ? '<span class="badge ar">مجلة عربية محكّمة</span>' : ''}
      <span class="badge">${esc(jn.group)}</span>
      ${jn.core ? '' : '<span class="badge adj" title="مجلة من حقل مجاور للإدارة العامة">مجال مجاور</span>'}
      <span class="badge">استشهادات: ${fmt(P.c[i])}</span>
      ${P.oa[i] ? '<span class="badge oa">مفتوحة الوصول</span>' : ''}
      ${tp ? `<button class="chip" data-topic="${P.tp[i]}">${esc(tp.ar)}</button>` : ''}
    </div>
    ${absHtml}
    <div class="actions">
      <a href="${url}" target="_blank" rel="noopener">${a ? 'فتح الورقة' : 'الملخص والورقة في موقع الناشر'} ↗</a>
      ${P.oa[i] ? `<a href="${esc(P.oa[i])}" target="_blank" rel="noopener">النص الكامل المجاني ↗</a>` : ''}
      ${a ? `<button data-toggle="${i}">عرض الملخص كاملاً</button>` : ''}
      <button data-similar="${i}">أوراق مشابهة</button>
      <button data-cite="${i}">نسخ المرجع (APA)</button>
      <button data-exp="bib" data-i="${i}">BibTeX</button>
      <button data-exp="ris" data-i="${i}">RIS</button>
    </div>
  </article>`;
}
function apaAuthors(i){
  const names = (P.af[i]||[]).map(n => { const parts = n.trim().split(/\s+/); const last = parts.pop(); return last + (parts.length ? ', ' + parts.map(p => p[0] + '.').join(' ') : ''); });
  return names.length > 20 ? names.slice(0,19).join(', ') + ', . . . ' + names.at(-1) : names.length > 1 ? names.slice(0,-1).join(', ') + ', & ' + names.at(-1) : (names[0]||'');
}
function apa(i){
  const jn = M.journals[P.j[i]].name; const [v,is,p1,p2] = (P.bib && P.bib[i]) || [];
  let src = jn; if (v) src += ', ' + v + (is ? `(${is})` : ''); if (p1) src += ', ' + p1 + (p2 && p2 !== p1 ? '–' + p2 : '');
  return `${apaAuthors(i)} (${P.y[i]}). ${P.t[i]}. ${src}.${P.doi[i] ? ' https://doi.org/' + P.doi[i] : ''}`;
}
function bibtex(i){
  const [v,is,p1,p2] = (P.bib && P.bib[i]) || [];
  const first = ((P.af[i]||[''])[0].split(/\s+/).pop()||'paper').replace(/[^A-Za-z]/g,'');
  const key = first + P.y[i] + (P.t[i].match(/[A-Za-z]{4,}/)||['x'])[0];
  const f = [['author',(P.af[i]||[]).join(' and ')],['title',P.t[i]],['journal',M.journals[P.j[i]].name],['year',P.y[i]],['volume',v],['number',is],['pages',p1 ? p1 + (p2 && p2 !== p1 ? '--' + p2 : '') : ''],['doi',P.doi[i]]].filter(x => x[1]);
  return `@article{${key},\n` + f.map(([k,val]) => `  ${k} = {${String(val).replace(/[{}]/g,'')}}`).join(',\n') + '\n}';
}
function ris(i){
  const [v,is,p1,p2] = (P.bib && P.bib[i]) || [];
  const L = ['TY  - JOUR', ...(P.af[i]||[]).map(x => 'AU  - ' + x), 'TI  - ' + P.t[i], 'JO  - ' + M.journals[P.j[i]].name, 'PY  - ' + P.y[i]];
  if (v) L.push('VL  - ' + v); if (is) L.push('IS  - ' + is); if (p1) L.push('SP  - ' + p1); if (p2) L.push('EP  - ' + p2);
  if (P.doi[i]) L.push('DO  - ' + P.doi[i], 'UR  - https://doi.org/' + P.doi[i]);
  L.push('ER  - '); return L.join('\n');
}
function download(name, text, type){
  const b = new Blob([text], {type: type + ';charset=utf-8'}); const u = URL.createObjectURL(b);
  const a = document.createElement('a'); a.href = u; a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(u), 1000);
}
function exportRefs(ids, fmtName){
  if (fmtName === 'bib') download('pa-atlas-references.bib', ids.map(bibtex).join('\n\n'), 'application/x-bibtex');
  else if (fmtName === 'ris') download('pa-atlas-references.ris', ids.map(ris).join('\n\n'), 'application/x-research-info-systems');
  else download('pa-atlas-references-apa.txt', ids.map(apa).sort((x,y) => x.localeCompare(y)).join('\n\n'), 'text/plain');
}
function similar(i){
  if (!EMB) return [];
  const qv = new Float32Array(DIM); for (let d = 0; d < DIM; d++) qv[d] = EMB[i*DIM + d];
  const s = semScores(qv); const ids = [];
  for (let k = 0; k < N; k++) if (k !== i) ids.push(k);
  ids.sort((a,b) => s[b] - s[a]);
  return ids.slice(0, 10);
}
function openModal(html){ $('#modalBody').innerHTML = html; $('#modal').hidden = false; }
$('#modalX').onclick = () => $('#modal').hidden = true;
$('#modal').addEventListener('click', e => { if (e.target.id === 'modal') $('#modal').hidden = true; });

document.addEventListener('click', async e => {
  const fb = e.target.closest('[data-fb]');
  if (fb){ e.preventDefault(); go('about'); setTimeout(() => document.getElementById('feedback').scrollIntoView({behavior:'smooth'}), 50); return; }
  const ex = e.target.closest('[data-exp]');
  if (ex){
    const ids = ex.dataset.i != null ? [+ex.dataset.i] : (current.filtered || []).slice(0, 200);
    exportRefs(ids, ex.dataset.exp); return;
  }
  const au = e.target.closest('[data-author]');
  if (au){ $('#modal').hidden = true; go('search'); showAuthor(au.dataset.author); return; }
  const t = e.target.closest('[data-topic],[data-similar],[data-cite],[data-toggle],[data-ex],[data-j],[data-issue]');
  if (!t) return;
  if (t.dataset.topic != null){ $('#modal').hidden = true; go('search'); $('#fGroup').value = ''; fillTopics(); showTopic(+t.dataset.topic); }
  else if (t.dataset.similar != null){
    const i = +t.dataset.similar; const ids = similar(i);
    openModal(`<h2>أوراق مشابهة لـ: <span dir="ltr">${esc(P.t[i])}</span></h2><div class="results">${ids.map(card).join('')}</div>`);
  }
  else if (t.dataset.cite != null){
    const txt = apa(+t.dataset.cite);
    try{ await navigator.clipboard.writeText(txt); t.textContent = '✓ تم النسخ'; }catch{ openModal(`<p dir="ltr">${esc(txt)}</p>`); }
  }
  else if (t.dataset.toggle != null){ const el = $('#abs' + t.dataset.toggle); el.classList.toggle('open'); t.textContent = el.classList.contains('open') ? 'إخفاء' : 'عرض الملخص كاملاً'; }
  else if (t.dataset.ex != null){ $('#q').value = t.dataset.ex; runSearch(t.dataset.ex); }
  else if (t.dataset.issue != null && current.journal != null){ showJournal(current.journal, t.dataset.issue); }
  else if (t.dataset.j != null){ go('search'); $('#fJ').value = t.dataset.j; syncJournalBox(); $('#q').value = ''; showJournal(+t.dataset.j); }
});

function showTopic(ti){
  currentTopic = ti; lastQuery = '';
  const t = M.topics[ti]; $('#welcome').hidden = true;
  let ids = []; for (let i = 0; i < N; i++) if (P.tp[i] === ti && passes(i)) ids.push(i);
  const s = $('#fSort').value;
  ids.sort(s === 'new' ? (a,b) => P.y[b]-P.y[a] || P.c[b]-P.c[a] : (a,b) => P.c[b]-P.c[a]);
  const area = M.areas[t.area];
  $('#topicHits').innerHTML = `<span class="chip area">${esc(area.ar)}</span> ← <b>${esc(t.ar)}</b> <span class="muted" dir="ltr">${esc(t.en)}</span>`;
  current = {ids, score: new Float32Array(N), filtered: ids}; shown = 0;
  $('#results').innerHTML = '';
  $('#resInfo').textContent = `${fmt(ids.length)} ورقة في هذا الموضوع${s==='rel' ? ' (مرتبة بالأكثر استشهاداً)' : ''}`;
  renderInsights(ids, ids, ti);
  showMore();
  window.scrollTo({top:0, behavior:'smooth'});
}
// ---------------- journal issues browser ----------------
function volIss(i){
  const d = P.doi[i] || '', b = P.bib[i] || [];
  let m = /^10\.(36715|33948)\/\d{4}-(\d{3})-(\d{3})-\d+$/i.exec(d);
  if (m) return [String(+m[2]), String(+m[3])];
  m = /ksu-cba-(\d+)-(\d+)-\d+$/i.exec(d);
  if (m && !b[0]) return [m[1], m[2]];
  return [b[0] || '', b[1] || ''];
}
function journalIssues(ji){
  const g = new Map();
  for (let i = 0; i < N; i++) if (P.j[i] === ji){
    const [v, n] = volIss(i);
    const k = v && n ? `${P.y[i]}|${v}|${n}` : P.y[i] >= M.years[1] - 1 ? 'early' : `${P.y[i]}|?|?`;
    if (!g.has(k)) g.set(k, []); g.get(k).push(i);
  }
  const keys = [...g.keys()].filter(k => k !== 'early').sort((a,b) => {
    const [ya,va,na] = a.split('|'), [yb,vb,nb] = b.split('|');
    return (+yb - +ya) || (parseInt(vb) - parseInt(va)) || (irank(nb) - irank(na)) || nb.localeCompare(na);
  });
  if (g.has('early')) keys.push('early');
  return {g, keys};
}
function irank(n){ const x = parseInt(n); if (isNaN(x)) return -2000; return x >= 900 ? -1000 + x : x; }
function pageOf(i){ const b = P.bib[i] || []; return parseInt(b[2]) || 1e9; }
function showJournal(ji, key){
  currentTopic = null; lastQuery = '';
  $('#welcome').hidden = true;
  const {g, keys} = journalIssues(ji);
  if (!keys.length){ current = {ids: [], score: new Float32Array(N), journal: ji}; rerun(); return; }
  if (key == null || !g.has(key) && key !== 'all') key = keys.find(k => k !== 'early' && !k.includes('|?|')) || keys[0];
  const hasEarly = g.has('early');
  const label = k => {
    if (k === 'early') return `منشورة إلكترونياً مسبقاً ولم تُسند إلى عدد بعد (${g.get(k).length})`;
    const [y, v, n] = k.split('|'); if (v === '?') return `${y} — دراسات لم يُحدَّد عددها (${g.get(k).length})`; return `${y} — المجلد ${v}، ${parseInt(n) >= 900 ? 'عدد خاص' : 'العدد ' + n} (${g.get(k).length})`;
  };
  const latest = keys.find(k => k !== 'early' && !k.includes('|?|'));
  const opts = [`<option value="all">كل الأعداد</option>`].concat(keys.map(k => `<option value="${k}"${k===key?' selected':''}>${label(k)}${k===latest?' — أحدث عدد':''}</option>`)).join('');
  const jn = M.journals[ji];
  $('#topicHits').innerHTML = `<div class="issuebar"><b>${esc(jn.name)}</b> <label>العدد: <select id="issueSel">${opts}</select></label>${hasEarly && key !== 'early' ? ` <button class="linkbtn" data-issue="early">الدراسات المنشورة إلكترونياً قبل صدور عددها</button>` : ''}</div>`;
  if (key === 'all') $('#issueSel').value = 'all';
  $('#issueSel').onchange = e => showJournal(ji, e.target.value);
  let ids = key === 'all' ? keys.flatMap(k => g.get(k)) : g.get(key).slice();
  if (key !== 'all') ids.sort((a,b) => pageOf(a) - pageOf(b) || P.y[b] - P.y[a]);
  current = {ids, score: new Float32Array(N), journal: ji, issue: key};
  rerun();
  $('#resInfo').textContent = `${fmt(current.filtered.length)} دراسة ${key === 'all' ? 'في كل أعداد المجلة المفهرسة' : key === 'early' ? 'منشورة إلكترونياً' : 'في هذا العدد'}`;
}

// ---------------- insights: trend, researchers, related topics, export ----------------
let YT = null;
function yearTotals(){ if (YT) return YT; YT = {}; for (let i = 0; i < N; i++) YT[P.y[i]] = (YT[P.y[i]]||0) + 1; return YT; }
function trendSet(ids){
  // the studies that really address the query: those naming the exact term (phrase), or, when that is
  // rare, those naming its core word anywhere in the library (within the active filters); else the closest 300
  let ph = [];
  if (current.pb){ let mx = 0; for (const i of ids) if (current.pb[i] > mx) mx = current.pb[i];
    if (mx > 0) ph = ids.filter(i => current.pb[i] >= mx * 0.6); }
  if (ph.length >= 20) return ph;
  if (current.core && current.core.some(v => v)){
    const s = []; for (let i = 0; i < N; i++) if (current.core[i] && passes(i)) s.push(i);
    if (s.length >= 10) return s;
  }
  if (ph.length >= 5) return ph;
  return ids.slice(0, 300);
}
function years(){ const y = []; for (let k = M.years[0]; k <= M.years[1]; k++) y.push(k); return y; }
function trendSVG(series, opts={}){
  // series: [{name, color, vals:{year:share}}]
  const ys = years(), W = 560, H = opts.h || 170, pl = 40, pr = 12, pt = 12, pb = 26;
  const mx = Math.max(0.0001, ...series.flatMap(s => ys.map(y => s.vals[y]||0)));
  const x = k => pl + (k/(ys.length-1)) * (W-pl-pr), yv = v => pt + (1 - v/mx) * (H-pt-pb);
  let g = `<svg viewBox="0 0 ${W} ${H}" class="trend" role="img" aria-label="${esc(opts.label||'تطور عدد الدراسات عبر السنوات')}" direction="ltr">`;
  for (let t = 0; t <= 3; t++){ const v = mx*t/3, yy = yv(v); g += `<line x1="${pl}" x2="${W-pr}" y1="${yy}" y2="${yy}" class="grid"/><text x="${pl-6}" y="${yy+4}" class="ax" text-anchor="end">${opts.pct ? (v*100).toFixed(v*100<1?1:0)+'%' : Math.round(v)}</text>`; }
  ys.forEach((y,k) => { if (k % 2 === 0 || k === ys.length-1) g += `<text x="${x(k)}" y="${H-8}" class="ax" text-anchor="middle">${y}</text>`; });
  for (const s of series){
    const full = opts.partialLast ? ys.slice(0, -1) : ys;
    const pts = full.map((y,k) => `${x(k)},${yv(s.vals[y]||0)}`).join(' ');
    g += `<polyline points="${pts}" fill="none" stroke="${s.color}" stroke-width="2.5" stroke-linejoin="round"/>`;
    if (opts.partialLast){ const k = ys.length-1; g += `<line x1="${x(k-1)}" y1="${yv(s.vals[ys[k-1]]||0)}" x2="${x(k)}" y2="${yv(s.vals[ys[k]]||0)}" stroke="${s.color}" stroke-width="2" stroke-dasharray="4 4"/>`; }
    ys.forEach((y,k) => { const last = opts.partialLast && k === ys.length-1;
      const tip = `${esc(s.name)} — ${y}: ${opts.pct ? ((s.vals[y]||0)*100).toFixed(2)+'%' : (s.vals[y]||0)}${s.raw ? ' (' + (s.raw[y]||0) + ' دراسة)' : ''}${last ? ' — سنة غير مكتملة' : ''}`;
      g += `<circle cx="${x(k)}" cy="${yv(s.vals[y]||0)}" r="3" fill="${last ? '#fff' : s.color}" stroke="${s.color}" stroke-width="1.5"><title>${tip}</title></circle>`; });
  }
  return g + '</svg>';
}
function shareByYear(set){
  const c = {}; for (const i of set) c[P.y[i]] = (c[P.y[i]]||0) + 1;
  const T = yearTotals(), out = {}, raw = {}; for (const y of years()){ out[y] = (c[y]||0) / (T[y]||1); raw[y] = c[y]||0; }
  return {share: out, raw};
}
// Trend verdict on the topic's SHARE of all atlas studies each year (so growth of the whole literature
// does not read as growth of the topic), over complete years only, by a least-squares line weighted by
// each year's total. Rising/declining: the share in the last 3 complete years differs from the first 3 by
// 30% or more in the same direction as the fitted line; 'clear' when the line fits the years (R² ≥ 0.4),
// 'tendency with fluctuation' otherwise. A mid-period peak that has since halved is reported as such.
function trendVerdict(raw){
  const cy = M.years[1];
  const ys = years().filter(y => y < cy), T = yearTotals();
  const n = ys.reduce((s,y) => s + raw[y], 0);
  if (n < 30) return {label: '', text: n ? `عدد الدراسات (${fmt(n)}) غير كافٍ للحكم على الاتجاه.` : ''};
  const sh = ys.map(y => raw[y] / T[y]), w = ys.map(y => T[y]);
  const W = w.reduce((a,b)=>a+b,0), mx = ys.reduce((s,y,k)=>s+w[k]*y,0)/W, my = sh.reduce((s,v,k)=>s+w[k]*v,0)/W;
  let sxy = 0, sxx = 0, syy = 0;
  ys.forEach((y,k) => { sxy += w[k]*(y-mx)*(sh[k]-my); sxx += w[k]*(y-mx)**2; syy += w[k]*(sh[k]-my)**2; });
  const slope = sxy / sxx, r2 = syy ? (sxy*sxy)/(sxx*syy) : 0;
  const f0 = my + slope*(ys[0]-mx), f1 = my + slope*(ys[ys.length-1]-mx);
  const rel = f1 / Math.max(f0, 1e-9);
  const early = ys.slice(0,3), late = ys.slice(-3);
  const c0 = early.reduce((s,y)=>s+raw[y],0), c1 = late.reduce((s,y)=>s+raw[y],0);
  const p0 = c0 / early.reduce((s,y)=>s+T[y],0), p1 = c1 / late.reduce((s,y)=>s+T[y],0);
  const q = p1 / Math.max(p0, 1e-9);  // the same early/late shares that the text shows
  let label;
  const kPeak = sh.indexOf(Math.max(...sh)), pLate = late.reduce((s2,y)=>s2+raw[y],0) / late.reduce((s2,y)=>s2+T[y],0);
  if (kPeak > 0 && kPeak < ys.length - 2 && sh[kPeak] > 2 * Math.max(sh[0], 1e-9) && pLate < 0.6 * sh[kPeak])
    label = `بلغ ذروته في ${ys[kPeak]} ثم تراجع`;
  else if (c0 <= 3 && c1 >= 15) label = 'موضوع ناشئ: يكاد يغيب في بداية الفترة ويظهر بوضوح في السنوات الأخيرة';
  else if (q >= 1.3 && slope > 0 && r2 >= 0.4) label = 'اهتمام متصاعد';
  else if (q <= 0.77 && slope < 0 && r2 >= 0.4) label = 'اهتمام متراجع';
  else if (q >= 1.3 && slope > 0) label = 'ميل إلى التصاعد مع تذبذب بين السنوات';
  else if (q <= 0.77 && slope < 0) label = 'ميل إلى التراجع مع تذبذب بين السنوات';
  else if (r2 < 0.4 && Math.max(...sh) > 1.6 * Math.max(my, 1e-9)) label = 'اهتمام متذبذب دون اتجاه ثابت';
  else label = 'اهتمام مستقر نسبياً';
  const pct = v => (v*100).toFixed(v*100 < 1 ? 2 : 1) + '%';
  const text = `حصته من دراسات الأطلس ${pct(p0)} في ${early[0]}–${early[early.length-1]} مقابل ${pct(p1)} في ${late[0]}–${late[late.length-1]}.`;
  return {label, text};
}
function topAuthors(set, k=8){
  const m = new Map();
  for (const i of set) for (const a of (P.af[i]||[])){ const o = m.get(a) || {n:0, c:0}; o.n++; o.c += P.c[i]; m.set(a, o); }
  return [...m.entries()].filter(([,o]) => o.n >= 2).sort((x,y) => y[1].n - x[1].n || y[1].c - x[1].c).slice(0, k);
}
// concepts studied together with the query, from the terms each paper uses
const CGEN = new Set(['public sector','public administration','public management','public organizations','public organization','public service','public services','case study','literature review','systematic review','united states','new public','sector organizations','local government','government agencies','empirical evidence','mixed methods','panel data','survey data','policy implications','theoretical framework','research agenda','higher education','developing countries','european union','covid-19 pandemic','china','health care','public policy']);
let ENAR = null;
function enToAr(){
  if (ENAR) return ENAR; ENAR = new Map();
  if (GL) for (const [k,v] of GL) for (const seg of [v, ...v.split(/\s+(?=[a-z])/)]) if (!ENAR.has(v)) ENAR.set(v, k);
  return ENAR;
}
let VDF = null;
function varSets(){ // papers per research variable
  if (VDF) return VDF; VDF = M.vars.map(v => { const ids = new Set(v[2]); const s = []; for (let i = 0; i < N; i++) if (P.ph[i].some(k => ids.has(k))) s.push(i); return s; }); return VDF;
}
function coConcepts(tset){
  if (tset.length < 5 || !M.vars) return [];
  const vs = varSets(), inSet = new Set(tset), q = new Set(current.phraseIds || []);
  const qwords = new Set((current.qEn || '').toLowerCase().match(/[a-z0-9-]+/g) || []);
  const out = [];
  M.vars.forEach((v, n) => {
    if (v[2].some(k => q.has(k))) return;
    if (v[1].split(' ').every(w => qwords.has(w))) return;
    let c = 0; for (const i of vs[n]) if (inSet.has(i)) c++;
    if (c < (tset.length < 30 ? 2 : 3)) return;
    const lift = c / (vs[n].length / N * tset.length); if (lift < 1.5) return;
    out.push({n, c, lift});
  });
  return out.sort((x,y) => y.c - x.c).slice(0, 10);
}
function showCombo(n){
  const vs = new Set(varSets()[n]); const set = (current.tset || []).filter(i => vs.has(i));
  set.sort((a,b) => P.c[b] - P.c[a]);
  openModal(`<h2>الدراسات التي ورد فيها موضوعك ومفهوم «${esc(M.vars[n][0])}» <span class="muted" dir="ltr">${esc(M.vars[n][1])}</span> — ${fmt(set.length)} دراسة</h2><div class="results">${set.slice(0,200).map(card).join('')}</div>`);
}
document.addEventListener('click', e => { const b = e.target.closest('[data-co]'); if (b) showCombo(+b.dataset.co); });

function renderInsights(tset, ids, ti){
  current.tset = tset;
  const box = $('#insights');
  if (!ids.length){ box.innerHTML = ''; return; }
  const {raw, share} = shareByYear(tset);
  const tv = trendVerdict(raw);
  const auth = topAuthors(tset);
  const rel = ti != null ? (M.topics[ti].rel || []).filter(r => r[1] > 0.8).slice(0, 5) : [];
  box.innerHTML = `<details class="insights" ${innerWidth > 640 ? 'open' : ''}><summary>نظرة تحليلية على النتائج</summary>
    <div class="ingrid">
      <div class="incard"><h4>الاتجاه البحثي عبر السنوات</h4>${trendSVG([{name:'نسبة الدراسات', color:'#0f5f5a', vals:share, raw}], {h:150, pct:true, partialLast:true, label:'نسبة دراسات الموضوع من إنتاج الأطلس السنوي'})}
        <p class="muted">${tv.label ? '<b>' + tv.label + '.</b> ' : ''}${tv.text} سنة ${M.years[1]} غير مكتملة.</p></div>
      <div class="incard"><h4>الباحثون الأكثر نشراً ضمن نطاق الأطلس</h4>${auth.length ? `<ol class="authors">${auth.map(([n,o]) => `<li><button data-author="${esc(n)}" dir="ltr">${esc(n)}</button><span>${fmt(o.n)} دراسات · ${fmt(o.c)} استشهاداً</span></li>`).join('')}</ol><p class="muted">مرتبون بعدد دراساتهم في هذه النتائج داخل مجلات الأطلس فقط، والترتيب ليس تقييماً لمكانة الباحث أو جودة إنتاجه. الأسماء كما ترد في OpenAlex، وقد يظهر الباحث نفسه بصيغتين.</p>` : '<p class="muted">لا يوجد باحث له أكثر من دراسة في هذه النتائج.</p>'}</div>
      ${(() => { const co = coConcepts(tset); return co.length ? `<div class="incard"><h4>المفاهيم المتزامنة مع موضوع البحث</h4><ol class="authors">${co.map(o => `<li><button data-co="${o.n}">${esc(M.vars[o.n][0])}</button> <span class="arl" dir="ltr">${esc(M.vars[o.n][1])}</span><span title="عدد الدراسات التي ورد فيها المفهوم مع موضوعك">${fmt(o.c)} دراسة</span></li>`).join('')}</ol></div>` : ''; })()}
      ${rel.length ? `<div class="incard"><h4>موضوعات مرتبطة</h4><div class="chips">${rel.map(([j]) => `<button class="chip" data-topic="${j}">${esc(M.topics[j].ar)}</button>`).join('')}</div></div>` : ''}
    </div></details>`;
}
function showAuthor(name){
  currentTopic = null; lastQuery = '';
  $('#welcome').hidden = true; document.querySelector('.intro').hidden = true;
  const ids = []; for (let i = 0; i < N; i++) if ((P.af[i]||[]).includes(name)) ids.push(i);
  ids.sort((a,b) => P.y[b]-P.y[a]);
  $('#topicHits').innerHTML = `دراسات الباحث: <b dir="ltr">${esc(name)}</b>`;
  current = {ids, score: new Float32Array(N), filtered: ids}; shown = 0;
  $('#results').innerHTML = ''; $('#resInfo').textContent = `${fmt(ids.length)} دراسة في مجلات المكتبة`;
  renderInsights(ids, ids, null); showMore(); window.scrollTo({top:0, behavior:'smooth'});
}

// ---------------- trends tab ----------------
const TCOL = ['#0f5f5a','#c27c0e','#7a5195'];
function termSet(term){
  const en = translate(term);
  const pq = queryPhrases(en || term);
  if (pq.hits.length){
    const multi = pq.hits.filter(h => h[1] === 1).map(h => h[0]);
    const want = new Set(multi.length ? multi : pq.hits.map(h => h[0]));
    const s = []; for (let i = 0; i < N; i++) if (P.ph[i].some(k => want.has(k))) s.push(i);
    if (s.length) return s;
  }
  const toks = tokens(en || term); if (!toks.length) return [];
  const idx = keywordIndex(), s = []; for (let i = 0; i < N; i++) if (toks.every(w => idx[i].includes(w))) s.push(i);
  return s;
}
function runTrends(){
  const terms = $('#trendQ').value.split(/[،,]/).map(s => s.trim()).filter(Boolean).slice(0, 3);
  if (!terms.length) return;
  const series = terms.map((t,k) => { const s = termSet(t); const sh = shareByYear(s); return {name:t, color:TCOL[k], vals:sh.share, raw:sh.raw, n:s.length, tv:trendVerdict(sh.raw)}; });
  $('#trendOut').innerHTML = `<div class="incard trendbig">${trendSVG(series, {pct:true, h:260, partialLast:true, label:'نسبة الدراسات سنوياً'})}
    <div class="legend2">${series.map(s => `<span><i style="background:${s.color}"></i>${esc(s.name)}: ${fmt(s.n)} دراسة${s.tv.label ? ' — <b>' + s.tv.label + '</b>' : ''}${s.tv.text ? '<br><small>' + s.tv.text + '</small>' : ''}</span>`).join('')}</div>
    <p class="muted">النسبة = دراسات المصطلح في السنة ÷ كل دراسات المكتبة في السنة نفسها. سنة ${M.years[1]} لم تكتمل بعد.</p></div>`;
}
$('#trendForm').addEventListener('submit', e => { e.preventDefault(); runTrends(); });

// ---------------- Saudi tab ----------------
const SECN = {health:'الصحة',digital:'التحول الرقمي والتقنية',hr:'الموارد البشرية والعمل',finance:'المالية والاقتصاد',edu:'التعليم والجامعات',local:'البلديات والمدن',env:'الطاقة والبيئة والاستدامة',women:'المرأة والنوع الاجتماعي'};
let saFilter = null;
function renderSaudi(){
  const all = []; for (let i = 0; i < N; i++) if (P.sa[i] === 1) all.push(i);
  const sec = {}, ar = {};
  for (const i of all){ for (const s of P.sec[i]) sec[s] = (sec[s]||0) + 1; const a = M.topics[P.tp[i]].area; ar[a] = (ar[a]||0) + 1; }
  let ids = all;
  if (saFilter){ ids = all.filter(i => saFilter[0] === 's' ? P.sec[i].includes(saFilter[1]) : M.topics[P.tp[i]].area === +saFilter[1]); }
  ids.sort((a,b) => P.y[b]-P.y[a]);
  const chip = (key, label, n) => `<button class="chip ${saFilter && saFilter.join() === key.join() ? 'sel' : ''}" data-sa="${key.join(':')}">${esc(label)} (${n})</button>`;
  $('#saSummary').innerHTML = `<div class="incard"><h4>${fmt(all.length)} دراسة${saFilter ? ` — المعروض ${fmt(ids.length)}` : ''}</h4>
    <p class="muted">بحسب القطاع:</p><div class="chips">${Object.entries(sec).sort((x,y)=>y[1]-x[1]).map(([k,n]) => chip(['s',k], SECN[k], n)).join('')}</div>
    <p class="muted">بحسب القضية الإدارية:</p><div class="chips">${Object.entries(ar).sort((x,y)=>y[1]-x[1]).map(([k,n]) => chip(['a',k], M.areas[k].ar, n)).join('')}${saFilter ? '<button class="chip area" data-sa="">إظهار الكل ×</button>' : ''}</div>
    <p class="muted">${trendSVG([{name:'دراسات عن المملكة', color:'#0f5f5a', vals:shareByYear(all).raw}], {h:120, partialLast:true})}</p>
    <p class="muted">الحصر آلي: دراسة تذكر المملكة أو مدنها أو رؤية 2030 في عنوانها أو ملخصها أو كلماتها المفتاحية. التصنيف بحسب القطاع بالكلمات، وقد تقع الدراسة في أكثر من قطاع.</p></div>`;
  $('#saResults').innerHTML = ids.map(card).join('');
}
document.addEventListener('click', e => { const b = e.target.closest('[data-sa]'); if (!b) return; saFilter = b.dataset.sa ? b.dataset.sa.split(':') : null; renderSaudi(); });

// ---------------- examples ----------------
function buildExamples(){
  const ex = ['مقاومة الموظفين للتغيير في الجهات الحكومية','الذكاء الاصطناعي في الخدمات الحكومية','الاحتراق الوظيفي لدى العاملين في المستشفيات','الموازنة القائمة على الأداء','الدافعية للخدمة العامة','public sector innovation','المساءلة والشفافية','العمل عن بعد في القطاع العام'];
  $('#examples').innerHTML = ex.map(x => `<button class="chip" data-ex="${esc(x)}">${esc(x)}</button>`).join('');
}

// ---------------- topics tree ----------------
function buildTree(){
  const byArea = M.areas.map(() => []);
  M.topics.forEach((t,i) => byArea[t.area].push([t,i]));
  const order = (M.areaOrder || M.areas.map((a,i)=>i)).map(i => [M.areas[i], i]);
  $('#tree').innerHTML = order.map(([a,ai]) => `
    <div class="area" style="--c:${a.color}">
      <h3>${esc(a.ar)}</h3><div class="en">${esc(a.en)}</div><div class="n">${fmt(a.n)} ورقة · ${byArea[ai].length} موضوعاً</div>
      <ul>${byArea[ai].sort((x,y)=>(y[0].pin||0)-(x[0].pin||0) || y[0].n-x[0].n).map(([t,i]) => `<li data-topic="${i}"><span>${esc(t.ar)}</span><span class="c">${fmt(t.n)}</span></li>`).join('')}</ul>
    </div>`).join('');
}

// ---------------- journals ----------------
function buildJournals(){
  const rows = [];
  for (const g of M.groups){
    rows.push(`<tr class="grp"><td colspan="6">${esc(g)}</td></tr>`);
    M.journals.map((j,i)=>[j,i]).filter(([j]) => j.group === g).sort((a,b) => (b[0].sjr||0) - (a[0].sjr||0))
      .forEach(([j,i]) => rows.push(`<tr><td class="name">${j.url ? `<a href="${esc(j.url)}" target="_blank" rel="noopener" title="الموقع الرسمي للمجلة">${esc(j.name)} ↗</a>` : esc(j.name)}<br><button class="jpapers" data-j="${i}">تصفّح أعدادها وأحدث عدد</button></td><td>${j.q ? `<span class="q ${j.q}">${j.q}</span>` : '—'}</td><td>${j.sjr ?? '—'}</td><td>${j.core ? '<span class="badge core">متخصصة</span>' : '<span class="badge adj">مجال مجاور</span>'}${j.arabic ? ' <span class="badge ar">عربية</span>' : ''}</td><td>${fmt(j.n)}</td><td class="hide-m" dir="ltr" style="text-align:right">${esc(j.publisher||'')}</td></tr>`));
  }
  $('#jtable').innerHTML = `<table class="j"><thead><tr><th>المجلة</th><th>الربع</th><th>SJR</th><th>التخصص</th><th>الأوراق</th><th class="hide-m">الناشر</th></tr></thead><tbody>${rows.join('')}</tbody></table>`;
}
function buildAbout(){
  $('#citeLine').textContent = `${M.citeAs}`;
  $('#buildInfo').textContent = `آخر تحديث للبيانات: ${M.built} · ${fmt(N)} ورقة · ${fmt(M.journals.length)} مجلة`;
}

// ---------------- map ----------------
let mapInit = false;
function initMap(){
  if (mapInit) return; mapInit = true;
  const cv = $('#map'), ctx = cv.getContext('2d'), tip = $('#mapTip');
  const hidden = new Set();
  let W, H, dpr, k = 1, ox = 0, oy = 0;
  const X = P.x, Y = P.y2;
  function size(){ dpr = devicePixelRatio || 1; W = cv.clientWidth; H = cv.clientHeight; cv.width = W*dpr; cv.height = H*dpr; draw(); }
  const base = () => Math.min(W, H) / 10000 * 0.94;
  const sx = x => (x - 5000) * base() * k + W/2 + ox;
  const sy = y => (y - 5000) * base() * k + H/2 + oy;
  function draw(){
    ctx.setTransform(dpr,0,0,dpr,0,0); ctx.clearRect(0,0,W,H);
    const r = Math.max(1.2, Math.min(4, 1.3 * Math.sqrt(k)));
    ctx.globalAlpha = .7;
    for (let i = 0; i < N; i++){
      const a = M.topics[P.tp[i]].area; if (hidden.has(a)) continue;
      const px = sx(X[i]), py = sy(Y[i]); if (px < -5 || py < -5 || px > W+5 || py > H+5) continue;
      ctx.fillStyle = M.areas[a].color; ctx.fillRect(px - r/2, py - r/2, r, r);
    }
    ctx.globalAlpha = 1; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    // topic labels, biggest first, skipping any that would overlap a placed label
    const placed = [];
    const order = M.topics.map((t,i)=>i).sort((a,b) => M.topics[b].n - M.topics[a].n).slice(0, Math.round(30 * k));
    const fs = Math.min(13, 10.5 + Math.log2(k));
    ctx.font = `600 ${fs}px "IBM Plex Sans Arabic", sans-serif`;
    for (const i of order){
      const t = M.topics[i]; if (hidden.has(t.area)) continue;
      const px = sx(t.cx), py = sy(t.cy); if (px < 20 || py < 10 || px > W-20 || py > H-10) continue;
      const w = ctx.measureText(t.ar).width + 8, h = fs + 6;
      const box = [px - w/2, py - h/2, px + w/2, py + h/2];
      if (placed.some(b => !(box[2] < b[0] || box[0] > b[2] || box[3] < b[1] || box[1] > b[3]))) continue;
      placed.push(box);
      ctx.lineWidth = 3.5; ctx.strokeStyle = 'rgba(255,255,255,.92)'; ctx.strokeText(t.ar, px, py);
      ctx.fillStyle = '#1d2433'; ctx.fillText(t.ar, px, py);
    }
  }
  function nearest(mx, my){
    let best = -1, bd = 100;
    for (let i = 0; i < N; i++){
      if (hidden.has(M.topics[P.tp[i]].area)) continue;
      const dx = sx(X[i]) - mx, dy = sy(Y[i]) - my, d = dx*dx + dy*dy;
      if (d < bd){ bd = d; best = i; }
    }
    return best;
  }
  function zoomAt(f, mx, my){
    const nk = Math.min(60, Math.max(.8, k*f)); f = nk / k;
    ox = mx - W/2 - (mx - W/2 - ox) * f; oy = my - H/2 - (my - H/2 - oy) * f; k = nk; draw();
  }
  cv.addEventListener('wheel', e => { e.preventDefault(); const b = cv.getBoundingClientRect(); zoomAt(e.deltaY < 0 ? 1.2 : 1/1.2, e.clientX - b.left, e.clientY - b.top); }, {passive:false});
  let drag = null, moved = false; const pts = new Map(); let pinch = null;
  cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); drag = [e.clientX, e.clientY, ox, oy]; moved = false; if (pts.size === 2){ const [a,b] = [...pts.values()]; pinch = Math.hypot(a[0]-b[0], a[1]-b[1]); } });
  cv.addEventListener('pointermove', e => {
    const b = cv.getBoundingClientRect();
    if (pts.has(e.pointerId)) pts.set(e.pointerId, [e.clientX, e.clientY]);
    if (pts.size === 2 && pinch){ const [p1,p2] = [...pts.values()]; const d = Math.hypot(p1[0]-p2[0], p1[1]-p2[1]); zoomAt(d/pinch, (p1[0]+p2[0])/2 - b.left, (p1[1]+p2[1])/2 - b.top); pinch = d; moved = true; return; }
    if (drag && pts.size === 1){ const dx = e.clientX - drag[0], dy = e.clientY - drag[1]; if (Math.abs(dx)+Math.abs(dy) > 3) moved = true; ox = drag[2] + dx; oy = drag[3] + dy; draw(); tip.hidden = true; return; }
    if (e.pointerType === 'mouse'){
      const i = nearest(e.clientX - b.left, e.clientY - b.top);
      if (i >= 0){ tip.hidden = false; tip.innerHTML = `${esc(P.t[i])}<br><span style="opacity:.75">${esc(M.journals[P.j[i]].name)} · ${P.y[i]}</span>`; tip.style.left = Math.min(W - 330, e.clientX - b.left + 12) + 'px'; tip.style.top = (e.clientY - b.top + 12) + 'px'; }
      else tip.hidden = true;
    }
  });
  const end = e => { pts.delete(e.pointerId); if (pts.size < 2) pinch = null;
    if (drag && !moved && e.type === 'pointerup'){ const b = cv.getBoundingClientRect(); const i = nearest(e.clientX - b.left, e.clientY - b.top); if (i >= 0){ $('#mapCard').innerHTML = card(i); $('#mapCard').scrollIntoView({behavior:'smooth', block:'nearest'}); } }
    if (!pts.size) drag = null; };
  cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
  cv.addEventListener('pointerleave', () => tip.hidden = true);
  $('#zin').onclick = () => zoomAt(1.5, W/2, H/2);
  $('#zout').onclick = () => zoomAt(1/1.5, W/2, H/2);
  $('#zreset').onclick = () => { k = 1; ox = oy = 0; draw(); };
  $('#legend').innerHTML = `<button class="lgt" id="lgt">المجالات ▾</button><div id="lgl">` + (M.areaOrder || M.areas.map((a,i)=>i)).map(i => [M.areas[i], i]).map(([a,i]) => `<div data-area="${i}"><i style="background:${a.color}"></i>${esc(a.ar)}</div>`).join('') + '</div>';
  if (innerWidth < 700) $('#lgl').hidden = true;
  $('#lgt').onclick = () => { $('#lgl').hidden = !$('#lgl').hidden; };
  $('#legend').addEventListener('click', e => { const d = e.target.closest('[data-area]'); if (!d) return; const a = +d.dataset.area; hidden.has(a) ? hidden.delete(a) : hidden.add(a); d.classList.toggle('off'); draw(); });
  new ResizeObserver(size).observe(cv); size();
}

// ---------------- feedback form (posts to the library's Google Form) ----------------
const FB_URL = 'https://docs.google.com/forms/d/e/1FAIpQLSc72gZpzfWLR0yiIfACnQlm6VorApsRoJakYpI5AJq3b7o-4Q/formResponse';
$('#feedback').addEventListener('submit', async e => {
  e.preventDefault();
  const msg = $('#fbMsg'), btn = $('#fbSend');
  const type = document.querySelector('input[name="t"]:checked');
  const note = $('#fbNote').value.trim();
  msg.className = 'fbmsg err';
  if (!type){ msg.textContent = 'اختر نوع الملاحظة.'; return; }
  if (!note){ msg.textContent = 'اكتب نص الملاحظة.'; $('#fbNote').focus(); return; }
  const body = new URLSearchParams({
    'entry.1738069429': type.value, 'entry.1172782139': note,
    'entry.956068967': $('#fbName').value.trim(), 'entry.1579844734': $('#fbEmail').value.trim()
  });
  btn.disabled = true; msg.className = 'fbmsg'; msg.textContent = 'جارٍ الإرسال…';
  try{
    await fetch(FB_URL, { method: 'POST', mode: 'no-cors', body });
    $('#feedback').reset();
    msg.className = 'fbmsg ok'; msg.textContent = '✓ وصلت ملاحظتك، شكراً لك على المساهمة في تطوير المكتبة.';
  }catch(err){
    msg.className = 'fbmsg err'; msg.textContent = 'تعذّر الإرسال، تحقق من اتصالك بالإنترنت وحاول مرة أخرى.';
  }
  btn.disabled = false;
});

// ---------------- routing ----------------
document.addEventListener('click', e => { const b = e.target.closest('[data-go]'); if (b){ go(b.dataset.go); window.scrollTo({top:0}); } });
function fillMethod(){
  const set = (c, v) => document.querySelectorAll(c).forEach(e => e.textContent = v);
  set('.m-years', `${M.years[0]}–${M.years[1]}`); set('.m-journals', fmt(M.journals.length)); set('.m-n', fmt(N));
  set('.m-topics', fmt(M.topics.length)); set('.m-areas', fmt(M.areas.length));
  set('.m-built', `آخر تحديث للبيانات: ${M.built}.`); set('.mstat', `آخر تحديث للبيانات: ${M.built}.`);
}
function go(v){
  if (v === 'method') fillMethod();
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.view === v));
  document.querySelectorAll('.view').forEach(s => s.classList.toggle('active', s.id === 'view-' + v));
  if (v === 'map') initMap();
  if (v === 'saudi') renderSaudi();
}
document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => go(t.dataset.view)));
$('#searchForm').addEventListener('submit', e => { e.preventDefault(); const q = $('#q').value.trim(); if (q) runSearch(q); else browseAll(); });
$('#q').addEventListener('focus', () => { if (semState === 'idle') ensureModel(); }, {once:true});
$('#more').addEventListener('click', showMore);
function route(){
  const h = decodeURIComponent(location.hash.slice(1));
  if (h) history.replaceState(null, '', location.pathname + location.search); // a refresh opens a clean page
  if (h.startsWith('q=')){ $('#q').value = h.slice(2); runSearch(h.slice(2)); }
  else if (h.startsWith('topic=')) showTopic(+h.slice(6));
  else if (h === 'feedback'){ go('about'); setTimeout(() => document.getElementById('feedback').scrollIntoView(), 300); }
}
if (innerWidth <= 640) $('#fbox').open = false;
init().catch(e => { console.error(e); $('#stats').textContent = 'تعذّر تحميل البيانات.'; });
