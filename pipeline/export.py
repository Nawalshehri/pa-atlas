import json,numpy as np,sys,re,collections,datetime,os
sys.path.insert(0,'build'); from names import T,A
C=json.load(open('build/corpus.json')); E=np.load('build/emb.npy'); L=np.load('build/labels.npy'); XY=np.load('build/xy.npy')
J=json.load(open('journals.json')); G=json.load(open('site/data/glossary.json'))
DROP={"النظم الصحية وتمويلها"}
A=[a for a in A if a[0] not in DROP]
keepT=[t for a in A for t in a[3]]; tmap={t:i for i,t in enumerate(sorted(keepT))}
t2a={t:ai for ai,a in enumerate(A) for t in a[3]}
m=np.isin(L,keepT); idx=np.where(m)[0]
JUNK=re.compile(r'^(من الإصدارات الجديدة|كلمة العدد|افتتاحية العدد|محتويات العدد)|عرض كتاب|\\(عرض كتاب\\)')
idx=[i for i in idx if not JUNK.search(C[i]['t'])]
EXC=set(json.load(open('build/exclude_ids.json')))
idx=[i for i in idx if C[i]['id'] not in EXC]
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
    mm=L==t; topics[i]=dict(ar=T[t][0],en=T[t][1],area=t2a[t],pin=1 if t in (100,101,108) else 0,n=int(mm.sum()),cx=int(np.median(XYn[mm,0])),cy=int(np.median(XYn[mm,1])))
ORDER=['نظرية الإدارة العامة وإصلاحها','التخطيط الاستراتيجي والأداء والمساءلة','البيروقراطية والسياسة','النوع الاجتماعي والمساواة','القيادة والموارد البشرية والسلوك التنظيمي','الحوكمة التعاونية والشراكات والابتكار','القطاع غير الربحي','الحكومة الرقمية والذكاء الاصطناعي','الشفافية ومكافحة الفساد','السياسات العامة وعملية صنعها','التنظيم والحوكمة متعددة المستويات','الإدارة المحلية','المالية العامة والمحاسبة الحكومية','إدارة الأزمات وجائحة كورونا','إدارة المستشفيات والمنظمات الصحية','السياسة الصحية والتأمين الصحي','السياسات والتمويل الصحي في الدول النامية']
areas=[dict(ar=a[0],en=a[1],color=a[2],n=int(np.isin(L,a[3]).sum())) for a in A]
au=lambda a:'' if not a else (', '.join(a[:3])+(' et al.' if len(a)>3 else ''))
P=dict(id=[c['id'] for c in C],t=[c['t'] for c in C],y=[c['y'] for c in C],j=[jidx[c['j']] for c in C],au=[au(c['au']) for c in C],af=[c['au'] for c in C],
 doi=[c['doi'].replace('https://doi.org/','') for c in C],c=[c['c'] for c in C],tp=[tmap[int(l)] for l in L],kw=['; '.join(c['kw']) for c in C],
 oa=[c['oa'] or '' for c in C],x=XYn[:,0].astype(int).tolist(),y2=XYn[:,1].astype(int).tolist(),ha=[1 if len(c['a'])>100 else 0 for c in C],ph=ph)
B=json.load(open('build/biblio.json'))
bib=[B.get(c['id'],['','','','',[]]) for c in C]
P['bib']=[[b[0],b[1],b[2],b[3]] for b in bib]
SA=re.compile(r"\bsaudi|\bksa\b|riyadh|jeddah|jiddah|makkah|mecca|medina|madinah|dammam|vision 2030|kingdom of saudi|السعودي|المملكة العربية السعودية|بالمملكة|في المملكة|الرياض|جدة|مكة|المدينة المنورة|الدمام|رؤية 2030|رؤية المملكة",re.I)
P['sa']=[1 if SA.search(c['t']+' '+c['a']+' '+' '.join(c['kw'])) else (2 if 'SA' in b[4] else 0) for c,b in zip(C,bib)]
SECT=[('health', 'health|hospital|patient|physician|nurs|medical|clinic|(?<![\u0600-ۿ])(الصح|صحي|صحة|المستشف|مستشف|الطبي|طبي|الطبية|طبية)'), ('digital', 'digital|e-government|electronic government|e-services|artificial intelligence|\\bai\\b|cyber|open data|smart (city|cities|government)|information system|technology adoption|(?<![\u0600-ۿ])(الرقمي|رقمي|الالكتروني|الإلكتروني|إلكتروني|الكتروني|الذكاء الاصطناعي|التقني|تقني|السيبراني|البيانات|الحكومة الذكية)'), ('hr', 'employee|workforce|human resource|\\bhrm\\b|turnover|career|recruit|job satisfaction|staff|civil servant|(?<![\u0600-ۿ])(الموظف|موظف|الموارد البشرية|العاملين|الوظيف|وظيف|التدريب|المواهب|الخدمة المدنية)'), ('finance', 'fiscal|budget|financ|public spending|government spending|tax|oil revenue|econom|(?<![\u0600-ۿ])(المالي|مالي|الموازن|موازن|الإنفاق|الانفاق|الضريب|ضريب|الاقتصاد|اقتصاد|المحاسب|محاسب|الاستثمار)'), ('edu', 'universit|higher education|school|student|teacher|(?<![\u0600-ۿ])(الجامع|جامع|التعليم|المدارس|الطلاب|المعلم)'), ('local', 'municipal|local government|cities|urban|(?<![\u0600-ۿ])(البلدي|بلدي|البلديات|المدن|الحضري|المحلي|محلي)'), ('env', 'energy|environment|sustainab|climate|water|(?<![\u0600-ۿ])(الطاقة|طاقة|البيئ|بيئ|الاستدامة|المناخ|المياه)'), ('women', 'women|gender|female|(?<![\u0600-ۿ])(المرأة|المراة|النساء|الجندر|النوع الاجتماعي)')]
P['sec']=[[k for k,p in SECT if re.search(p,c['t']+' '+c['a']+' '+' '.join(c['kw']),re.I)] if s else [] for c,s in zip(C,P['sa'])]
# topic relations: centroid similarity
cent=np.zeros((len(tmap),E.shape[1]))
for t,i in tmap.items(): cent[i]=E[L==t].mean(0)
cent/=np.linalg.norm(cent,axis=1,keepdims=True); S=cent@cent.T
mu=S[~np.eye(len(S),dtype=bool)].mean(); sd=S[~np.eye(len(S),dtype=bool)].std()
for i,t in enumerate(topics):
    o=[j for j in np.argsort(-S[i]) if j!=i][:6]; t['rel']=[[int(j),round(float((S[i,j]-mu)/sd),2)] for j in o]
LIC={'cc-by':'CC BY','cc-by-nc':'CC BY-NC','cc-by-nc-nd':'CC BY-NC-ND','cc-by-nd':'CC BY-ND','cc-by-sa':'CC BY-SA','cc-by-nc-sa':'CC BY-NC-SA','public-domain':'Public domain (CC0)','cc0':'CC0'}
ABS={i:[c['a'],LIC[c['lic']]] for i,c in enumerate(C) if c['a'] and c['lic'] in LIC}
for j in J:
    j['n']=sum(1 for c in C if c['j']==j['id']); j['sjr']=float(str(j['sjr']).replace(',','.')) if j['sjr'] else None
journals=[dict(name=j['name'].replace('The International','International'),group=j['group'],core=bool(j.get('core')),arabic=bool(j.get('arabic')),url=j.get('url',''),q=j['q'],sjr=j['sjr'],publisher=j['publisher'],n=j['n']) for j in J]
meta=dict(built=datetime.date.today().isoformat(),journals=journals,groups=list(dict.fromkeys(j['group'] for j in J)),areas=areas,topics=topics,
 years=[min(P['y']),max(P['y'])],areaOrder=[[a['ar'] for a in areas].index(w) for w in ORDER],phrases=PH,embScale=float(127/np.abs(E).max()),
 citeAs="AlShehri, N. (2026). Public Administration Research Atlas [Online research library]. https://nawalshehri.github.io/pa-atlas/")
from vars import V as VARS
PHI={p:i for i,p in enumerate(PH)}
meta['vars']=[[ar,ens[0],[PHI[x] for x in ens if x in PHI]] for ar,ens in VARS if any(x in PHI for x in ens)]
D='site/data/'
json.dump(meta,open(D+'meta.json','w'),ensure_ascii=False,separators=(',',':'))
json.dump(P,open(D+'papers.json','w'),ensure_ascii=False,separators=(',',':'))
json.dump(ABS,open(D+'abstracts.json','w'),ensure_ascii=False,separators=(',',':'))
np.clip(np.round(E*meta['embScale']),-127,127).astype(np.int8).tofile(D+'emb.bin')
print(N,len(PH),len(ABS),'TL' ,'transformational leadership' in PH, {f:os.path.getsize(D+f)//1024 for f in os.listdir(D)})
