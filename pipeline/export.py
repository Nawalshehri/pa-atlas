import json,numpy as np,sys,re,collections,datetime,os
sys.path.insert(0,'build'); from names import T,A
C=json.load(open('build/corpus.json')); E=np.load('build/emb.npy'); L=np.load('build/labels.npy'); XY=np.load('build/xy.npy')
J=json.load(open('journals.json')); G=json.load(open('site/data/glossary.json'))
DROP={"النظم الصحية وتمويلها"}
A=[a for a in A if a[0] not in DROP]
keepT=[t for a in A for t in a[3]]; tmap={t:i for i,t in enumerate(sorted(keepT))}
t2a={t:ai for ai,a in enumerate(A) for t in a[3]}
m=np.isin(L,keepT); idx=np.where(m)[0]
C=[C[i] for i in idx]; E=E[idx]; L=L[idx]; XY=XY[idx]; N=len(C)
lo=np.percentile(XY,0.05,0); hi=np.percentile(XY,99.95,0); XY=np.clip(XY,lo,hi)
span=(hi-lo).max(); XYn=(XY-lo)/span*10000+(10000-(hi-lo)/span*10000)/2
# phrase vocabulary
STOP=set('of in to for and the a an on with by from at as is are be or its their into how what does do'.split())
V=set()
for v in list(G.values())+[t[1] for t in T.values()]:
    w=[x for x in re.findall(r"[a-z0-9-]+",v.lower().replace('&',' '))]
    for n in (2,3):
        for i in range(len(w)-n+1):
            g=w[i:i+n]
            if g[0] not in STOP and g[-1] not in STOP: V.add(' '.join(g))
    for x in w:
        if x not in STOP and len(x)>3: V.add(x)
txt=[' '+re.sub(r'[^a-z0-9-]+',' ',(c['t']+' . '+c['a']+' . '+' . '.join(c['kw'])).lower())+' ' for c in C]
hits={p:[i for i,t in enumerate(txt) if ' '+p+' ' in t] for p in V}
# corpus phrases: recurring 2-3 word terms in titles and keywords (concept-like)
from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(ngram_range=(2,3),stop_words='english',min_df=4,binary=True,token_pattern=r"[a-z0-9][a-z0-9-]+")
cv.fit([(c['t']+' . '+' . '.join(c['kw'])).lower() for c in C])
for p in cv.get_feature_names_out():
    if p not in hits: hits[p]=[i for i,t in enumerate(txt) if ' '+p+' ' in t]
PH=sorted(p for p,h in hits.items() if 0<len(h)<0.06*N)
ph=[[] for _ in range(N)]
for k,p in enumerate(PH):
    for i in hits[p]: ph[i].append(k)
jidx={j['id']:i for i,j in enumerate(J)}
topics=[None]*len(tmap)
for t,i in tmap.items():
    mm=L==t; topics[i]=dict(ar=T[t][0],en=T[t][1],area=t2a[t],pin=1 if t in (100,101) else 0,n=int(mm.sum()),cx=int(np.median(XYn[mm,0])),cy=int(np.median(XYn[mm,1])))
ORDER=['نظرية الإدارة العامة وإصلاحها','التخطيط الاستراتيجي والأداء والمساءلة','البيروقراطية والسياسة والمساواة','القيادة والموارد البشرية والسلوك التنظيمي','الحوكمة التعاونية والشراكات والابتكار','القطاع غير الربحي','الحكومة الرقمية والذكاء الاصطناعي','الشفافية ومكافحة الفساد','السياسات العامة وعملية صنعها','التنظيم والحوكمة متعددة المستويات','الحكم المحلي','المالية العامة والمحاسبة الحكومية','إدارة الأزمات وجائحة كورونا','إدارة المستشفيات والمنظمات الصحية','السياسة الصحية والتأمين الصحي','السياسات والتمويل الصحي في الدول النامية']
areas=[dict(ar=a[0],en=a[1],color=a[2],n=int(np.isin(L,a[3]).sum())) for a in A]
au=lambda a:'' if not a else (', '.join(a[:3])+(' et al.' if len(a)>3 else ''))
P=dict(id=[c['id'] for c in C],t=[c['t'] for c in C],y=[c['y'] for c in C],j=[jidx[c['j']] for c in C],au=[au(c['au']) for c in C],af=[c['au'] for c in C],
 doi=[c['doi'].replace('https://doi.org/','') for c in C],c=[c['c'] for c in C],tp=[tmap[int(l)] for l in L],kw=['; '.join(c['kw']) for c in C],
 oa=[c['oa'] or '' for c in C],x=XYn[:,0].astype(int).tolist(),y2=XYn[:,1].astype(int).tolist(),ha=[1 if len(c['a'])>100 else 0 for c in C],ph=ph)
LIC={'cc-by':'CC BY','cc-by-nc':'CC BY-NC','cc-by-nc-nd':'CC BY-NC-ND','cc-by-nd':'CC BY-ND','cc-by-sa':'CC BY-SA','cc-by-nc-sa':'CC BY-NC-SA','public-domain':'Public domain (CC0)','cc0':'CC0'}
ABS={i:[c['a'],LIC[c['lic']]] for i,c in enumerate(C) if c['a'] and c['lic'] in LIC}
for j in J:
    j['n']=sum(1 for c in C if c['j']==j['id']); j['sjr']=float(str(j['sjr']).replace(',','.')) if j['sjr'] else None
journals=[dict(name=j['name'].replace('The International','International'),group=j['group'],core=bool(j.get('core')),url=j.get('url',''),q=j['q'],sjr=j['sjr'],publisher=j['publisher'],n=j['n']) for j in J]
meta=dict(built=datetime.date.today().isoformat(),journals=journals,groups=list(dict.fromkeys(j['group'] for j in J)),areas=areas,topics=topics,
 years=[min(P['y']),max(P['y'])],areaOrder=[[a['ar'] for a in areas].index(w) for w in ORDER],phrases=PH,embScale=float(127/np.abs(E).max()),
 citeAs="AlShehri, N. (2026). Public Administration Research Atlas [Online research library]. https://nawalshehri.github.io/pa-atlas/")
D='site/data/'
json.dump(meta,open(D+'meta.json','w'),ensure_ascii=False,separators=(',',':'))
json.dump(P,open(D+'papers.json','w'),ensure_ascii=False,separators=(',',':'))
json.dump(ABS,open(D+'abstracts.json','w'),ensure_ascii=False,separators=(',',':'))
np.clip(np.round(E*meta['embScale']),-127,127).astype(np.int8).tofile(D+'emb.bin')
print(N,len(PH),len(ABS),'TL' ,'transformational leadership' in PH, {f:os.path.getsize(D+f)//1024 for f in os.listdir(D)})
