// أطلس أبحاث الإدارة العامة — static, client-side search library
const DIM = 384;
const MODEL_ID = 'Xenova/multilingual-e5-small';
const TF_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const PAGE = 20;

const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = n => n.toLocaleString('ar-SA');

let M, P, ABS = null, EMB = null, extractor = null, N = 0;
let semState = 'idle'; // idle | loading | ready | failed
let current = [], shown = 0, lastQuery = '';

// ---------------- load ----------------
const V = '20261206c';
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
    if (lastQuery) runSearch(lastQuery, true);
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
function buildFilters(){
  const g = $('#fGroup'); M.groups.forEach(x => g.add(new Option(x, x)));
  const j = $('#fJ');
  M.journals.map((x,i)=>[x,i]).sort((a,b)=>a[0].name.localeCompare(b[0].name)).forEach(([x,i]) => j.add(new Option(`${x.name} (${x.q||'—'})`, i)));
  const y0 = $('#fY0'), y1 = $('#fY1');
  for (let y = M.years[0]; y <= M.years[1]; y++){ y0.add(new Option(y, y)); y1.add(new Option(y, y)); }
  y0.value = M.years[0]; y1.value = M.years[1];
  ['#fGroup','#fQ','#fJ','#fY0','#fY1','#fSort','#fOpen','#fCore'].forEach(s => $(s).addEventListener('change', () => lastQuery || currentTopic != null ? rerun() : null));
}
function passes(i){
  const jn = M.journals[P.j[i]];
  const g = $('#fGroup').value, q = $('#fQ').value, j = $('#fJ').value;
  if (g && jn.group !== g) return false;
  if (q && jn.q !== q) return false;
  if (j !== '' && P.j[i] != +j) return false;
  const y = P.y[i]; if (y < +$('#fY0').value || y > +$('#fY1').value) return false;
  if ($('#fOpen').checked && !P.oa[i]) return false;
  if ($('#fCore').checked && !jn.core) return false;
  return true;
}

// ---------------- search ----------------
const STOP = new Set('the of and in a an to for on with by from at as is are be or its their into how what does do public'.split(' '));
function tokens(s){ return s.toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu,' ').split(/\s+/).filter(w => w.length > 2 && !STOP.has(w)); }
let KW = null;
function keywordIndex(){
  if (KW) return KW;
  KW = new Array(N);
  for (let i = 0; i < N; i++) KW[i] = (P.t[i] + ' ' + (P.kw[i]||'')).toLowerCase();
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
function queryPhrases(text){
  if (!PHI){ PHI = new Map(M.phrases.map((p,i) => [p,i])); }
  const w = text.toLowerCase().replace(/&/g,' ').match(/[a-z0-9-]+/g) || [];
  const used = new Array(w.length).fill(false); const hits = []; const list = [];
  for (const n of [3,2,1]){
    for (let i = 0; i + n <= w.length; i++){
      if (used.slice(i, i+n).some(Boolean)) continue;
      const k = PHI.get(w.slice(i, i+n).join(' '));
      if (k != null){ hits.push([k, n > 1 ? 1 : 0.5]); if (n > 1){ const g = w.slice(i,i+n); if (!GEN.has(g[0]) && !GEN.has(g[g.length-1])) list.push(g.join(' ')); } for (let j = i; j < i+n; j++) used[j] = true; }
    }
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
async function runSearch(q, silent){
  currentTopic = null;
  lastQuery = q.trim(); if (!lastQuery) return;
  $('#welcome').hidden = true; document.querySelector('.intro').hidden = true;
  if (semState === 'idle') ensureModel();
  const en = translate(lastQuery);
  const kw = keywordScores(en ? lastQuery + ' ' + en : lastQuery);
  const pq = queryPhrases(en || lastQuery);
  const pb = phraseBoost(pq);
  let score;
  if (semState === 'ready' && EMB){
    const qv = await embedQuery(lastQuery);
    const sem = semScores(qv);
    const scale = M.embScale || 127;
    score = new Float32Array(N);
    for (let i = 0; i < N; i++) score[i] = sem[i] / scale + 0.04 * kw.out[i] + 0.12 * pb[i] - (P.ha[i] ? 0 : 0.03);
  } else {
    score = kw.out;
    for (let i = 0; i < N; i++){ score[i] += pb[i]; if (score[i]) score[i] += Math.log1p(P.c[i]) * 0.001; }
  }
  let ids = [];
  for (let i = 0; i < N; i++) if (score[i] > 0) ids.push(i);
  ids.sort((a,b) => score[b] - score[a]);
  if (semState === 'ready') ids = ids.slice(0, 600); // semantic: keep the closest 600
  current = {ids, score};
  current.phrases = pq.list;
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
  const s = $('#fSort').value;
  if (s === 'new') ids.sort((a,b) => P.y[b] - P.y[a] || current.score[b] - current.score[a]);
  else if (s === 'cite') ids.sort((a,b) => P.c[b] - P.c[a]);
  current.filtered = ids; shown = 0;
  $('#results').innerHTML = '';
  $('#resInfo').textContent = ids.length
    ? (semState === 'ready' ? `${fmt(ids.length)} ورقة مرتبطة بموضوعك (بالكلمات المفتاحية والمعنى)` : `${fmt(ids.length)} ورقة تحتوي كلمات البحث`)
    + (current.phrases && current.phrases.length ? ` — الأوراق التي تتناول «${current.phrases.join('»، «')}» تحديداً تظهر أولاً` : '')
    : (semState === 'loading' ? 'لا نتائج بالكلمات المفتاحية بعد — انتظر اكتمال تجهيز البحث بالمعنى، وستظهر النتائج تلقائياً.' : 'لا توجد نتائج مطابقة للفلاتر المختارة.');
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
    <h3><a href="${url}" target="_blank" rel="noopener">${esc(P.t[i])}</a></h3>
    <div class="meta">${esc(P.au[i])}${P.au[i] ? ' · ' : ''}<i>${esc(jn.name)}</i> · ${P.y[i]}</div>
    <div class="badges">
      ${jn.q ? `<span class="q ${jn.q}" title="تصنيف المجلة في SCImago">${jn.q}</span>` : ''}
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
    </div>
  </article>`;
}
function apa(i){
  const au = P.af[i] || [];
  const names = au.map(n => { const parts = n.trim().split(/\s+/); const last = parts.pop(); return last + (parts.length ? ', ' + parts.map(p => p[0] + '.').join(' ') : ''); });
  let a = names.length > 20 ? names.slice(0,19).join(', ') + ', ... ' + names.at(-1) : names.length > 1 ? names.slice(0,-1).join(', ') + ', & ' + names.at(-1) : (names[0]||'');
  const jn = M.journals[P.j[i]].name;
  return `${a} (${P.y[i]}). ${P.t[i]}. ${jn}.${P.doi[i] ? ' https://doi.org/' + P.doi[i] : ''}`;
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
  const t = e.target.closest('[data-topic],[data-similar],[data-cite],[data-toggle],[data-ex],[data-j]');
  if (!t) return;
  if (t.dataset.topic != null){ $('#modal').hidden = true; go('search'); showTopic(+t.dataset.topic); }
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
  else if (t.dataset.j != null){ go('search'); $('#fJ').value = t.dataset.j; $('#q').value = ''; showJournal(+t.dataset.j); }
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
  showMore();
  window.scrollTo({top:0, behavior:'smooth'});
}
function showJournal(ji){
  currentTopic = null; lastQuery = '';
  $('#welcome').hidden = true; $('#topicHits').innerHTML = '';
  let ids = []; for (let i = 0; i < N; i++) if (P.j[i] === ji) ids.push(i);
  ids.sort((a,b) => P.y[b]-P.y[a]);
  current = {ids, score: new Float32Array(N)}; rerun();
}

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
      .forEach(([j,i]) => rows.push(`<tr><td class="name">${j.url ? `<a href="${esc(j.url)}" target="_blank" rel="noopener" title="الموقع الرسمي للمجلة">${esc(j.name)} ↗</a>` : esc(j.name)}<br><button class="jpapers" data-j="${i}">عرض أوراقها في المكتبة</button></td><td>${j.q ? `<span class="q ${j.q}">${j.q}</span>` : '—'}</td><td>${j.sjr ?? '—'}</td><td>${j.core ? '<span class="badge core">متخصصة</span>' : '<span class="badge adj">مجال مجاور</span>'}</td><td>${fmt(j.n)}</td><td class="hide-m" dir="ltr" style="text-align:right">${esc(j.publisher||'')}</td></tr>`));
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
function go(v){
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.view === v));
  document.querySelectorAll('.view').forEach(s => s.classList.toggle('active', s.id === 'view-' + v));
  if (v === 'map') initMap();
}
document.querySelectorAll('.tab').forEach(t => t.addEventListener('click', () => go(t.dataset.view)));
$('#searchForm').addEventListener('submit', e => { e.preventDefault(); runSearch($('#q').value); });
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
