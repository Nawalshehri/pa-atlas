import json,numpy as np,sys,os,datetime
sys.path.insert(0,'build'); from names import T,A
import umap
C=json.load(open('build/corpus.json')); E=np.load('build/emb.npy'); L=np.load('build/labels.npy'); J=json.load(open('journals.json'))
N=len(C); jidx={j['id']:i for i,j in enumerate(J)}
t2a={t:ai for ai,a in enumerate(A) for t in a[3]}
if os.path.exists('build/xy.npy'): XY=np.load('build/xy.npy')
else:
    XY=umap.UMAP(n_neighbors=30,min_dist=0.08,metric='cosine',random_state=42).fit_transform(E); np.save('build/xy.npy',XY)
lo,hi=np.percentile(XY,0.5,0),np.percentile(XY,99.5,0); XYn=np.clip((XY-lo)/(hi-lo),0,1)*10000
# shape check: square map coordinates
x=XYn[:,0].astype(int).tolist(); y=XYn[:,1].astype(int).tolist()
topics=[]
for k in range(100):
    m=L==k; topics.append(dict(ar=T[k][0],en=T[k][1],area=t2a[k],n=int(m.sum()),cx=int(np.median(XYn[m,0])),cy=int(np.median(XYn[m,1]))))
areas=[]
for ai,a in enumerate(A):
    m=np.isin(L,a[3]); areas.append(dict(ar=a[0],en=a[1],color=a[2],n=int(m.sum()),cx=int(np.median(XYn[m,0])),cy=int(np.median(XYn[m,1]))))
def au(c):
    a=c['au']; return '' if not a else (', '.join(a[:3])+(' et al.' if len(a)>3 else ''))
P=dict(id=[c['id'] for c in C],t=[c['t'] for c in C],y=[c['y'] for c in C],j=[jidx[c['j']] for c in C],au=[au(c) for c in C],af=[c['au'] for c in C],
 doi=[c['doi'].replace('https://doi.org/','') for c in C],c=[c['c'] for c in C],tp=[int(l) for l in L],kw=['; '.join(c['kw']) for c in C],
 oa=[c['oa'] if c['oa'] else '' for c in C],x=x,y2=y)
LIC={'cc-by':'CC BY','cc-by-nc':'CC BY-NC','cc-by-nc-nd':'CC BY-NC-ND','cc-by-nd':'CC BY-ND','cc-by-sa':'CC BY-SA','cc-by-nc-sa':'CC BY-NC-SA','public-domain':'Public domain (CC0)','cc0':'CC0'}
ABS={i:[c['a'],LIC[c['lic']]] for i,c in enumerate(C) if c['a'] and c['lic'] in LIC}
for j in J:
    j['n']=sum(1 for c in C if c['j']==j['id']); j['sjr']=float(str(j['sjr']).replace(',','.')) if j['sjr'] else None
journals=[dict(name=j['name'].replace('The International','International'),group=j['group'],q=j['q'],sjr=j['sjr'],publisher=j['publisher'],n=j['n']) for j in J]
groups=list(dict.fromkeys(j['group'] for j in J))
meta=dict(built=datetime.date.today().isoformat(),journals=journals,groups=groups,areas=areas,topics=topics,years=[min(P['y']),max(P['y'])],
 citeAs="AlShehri, N. (2026). Public Administration Research Atlas [Online research library]. https://nawalshehri.github.io/pa-atlas/")
os.makedirs('site/data',exist_ok=True)
json.dump(meta,open('site/data/meta.json','w'),ensure_ascii=False,separators=(',',':'))
json.dump(P,open('site/data/papers.json','w'),ensure_ascii=False,separators=(',',':'))
json.dump(ABS,open('site/data/abstracts.json','w'),ensure_ascii=False,separators=(',',':'))
q=np.clip(np.round(E*(127/np.abs(E).max())),-127,127).astype(np.int8); q.tofile('site/data/emb.bin')
print(N,len(ABS),{f:os.path.getsize('site/data/'+f)//1024 for f in os.listdir('site/data')})
