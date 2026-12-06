import requests,json,re,html,numpy as np,sys,collections
sys.path.insert(0,'build'); from embed import emb
SIDS=sys.argv[1].split(','); MAIN=SIDS[0]
def abs_(ii):
    if not ii: return ''
    return ' '.join(w for _,w in sorted((p,w) for w,ps in ii.items() for p in ps))
raw=[]
for sid in SIDS:
    page=1
    while True:
        d=requests.get('https://api.openalex.org/works',params={'filter':f'primary_location.source.id:{sid},publication_year:2016-2026','per-page':200,'page':page,'select':'id,doi,title,publication_year,authorships,primary_location,cited_by_count,keywords,open_access,biblio,type,abstract_inverted_index'}).json()
        raw+=d['results']
        if page*200>=d['meta']['count']: break
        page+=1
B=json.load(open('build/biblio.json')); C=json.load(open('build/corpus.json')); have={c['id'] for c in C}; out=[]
for w in raw:
    t=html.unescape((w.get('title') or '').strip()); t=re.sub(r'\s*:\s*,\s*',': ',t); t=re.sub(r'\s+',' ',t)
    if not t or w['id'].split('/')[-1] in have: continue
    a=html.unescape(abs_(w.get('abstract_inverted_index')))
    out.append(dict(id=w['id'].split('/')[-1],t=t,a=a,y=w['publication_year'],j=MAIN,au=[x['author']['display_name'] for x in (w.get('authorships') or [])][:12],
      doi=w.get('doi') or '',c=w.get('cited_by_count',0),lic=(w.get('primary_location') or {}).get('license') or '',kw=[k['display_name'] for k in (w.get('keywords') or [])][:6],oa=(w.get('open_access') or {}).get('oa_url') or ''))
    b=w.get('biblio') or {}; B[out[-1]['id']]=[b.get('volume') or '',b.get('issue') or '',b.get('first_page') or '',b.get('last_page') or '',sorted({c for x in (w.get('authorships') or []) for c in (x.get('countries') or [])})]
json.dump(B,open('build/biblio.json','w'))
G=json.load(open('site/data/glossary.json'))
def norm(s): s=re.sub('[ً-ْـ]','',s);s=re.sub('[أإآ]','ا',s);return s.replace('ى','ي').replace('ة','ه')
def canon(x):
    x=norm(x)
    if len(x)>4 and x.startswith('و'): x=x[1:]
    if re.match('^(بال|كال|فال)',x): x='ال'+x[3:]
    elif x.startswith('لل') and len(x)>4: x='ال'+x[2:]
    return x
GL={' '.join(canon(x) for x in k.split()):v for k,v in G.items()}
def tr(q):
    ws=[canon(x) for x in re.findall(r'[؀-ۿ]+',q)];o=[];i=0
    while i<len(ws):
        h=0
        for n in range(min(6,len(ws)-i),0,-1):
            v=GL.get(' '.join(ws[i:i+n]))
            if v: o.append(v);h=n;break
        i+=h or 1
    return ' '.join(o)
E=np.load('build/emb.npy');L=np.load('build/labels.npy');XY=np.load('build/xy.npy')
EP=emb(['passage: '+o['t']+'. '+(o['a'] or '') for o in out])
ens=[tr(o['t']) for o in out]
Qa=emb(['query: '+o['t'] for o in out]); Qe=emb(['query: '+(e or o['t']) for e,o in zip(ens,out)])
mu=E.mean(0); tops=sorted(set(L.tolist())); cent=np.array([E[L==t].mean(0)-mu for t in tops]); cent/=np.linalg.norm(cent,axis=1,keepdims=True)
Q=0.4*Qa+0.6*Qe-mu; Q/=np.linalg.norm(Q,axis=1,keepdims=True); S=Q@cent.T
if 86 in tops: S[:,tops.index(86)]-=0.04
lab=np.array([tops[i] for i in S.argmax(1)])
nn=np.argsort(-(Q@(E-mu).T),1)[:,:8]; xy=XY[nn].mean(1)
for o,e in zip(out,ens):
    if e and not o['kw']: o['kw']=[e]
C+=out; np.save('build/emb.npy',np.vstack([E,EP])); np.save('build/labels.npy',np.concatenate([L,lab])); np.save('build/xy.npy',np.vstack([XY,xy]))
json.dump(C,open('build/corpus.json','w'),ensure_ascii=False); print('added',len(out))
