import json,numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
C=json.load(open('build/corpus.json')); E=np.load('build/emb.npy')
K=100
km=KMeans(K,n_init=4,random_state=7).fit(E); lab=km.labels_
cent=km.cluster_centers_/np.linalg.norm(km.cluster_centers_,axis=1,keepdims=True)
ag=AgglomerativeClustering(n_clusters=16,linkage='ward').fit(cent); area=ag.labels_
docs=[' '.join(C[i]['t']+' '+C[i]['a'] for i in np.where(lab==k)[0]) for k in range(K)]
tv=TfidfVectorizer(stop_words='english',ngram_range=(1,2),min_df=2,max_df=0.5,sublinear_tf=True)
X=tv.fit_transform(docs); terms=np.array(tv.get_feature_names_out())
out=[]
for k in range(K):
    idx=np.where(lab==k)[0]; sims=E[idx]@cent[k]; top=idx[np.argsort(-sims)[:6]]
    tt=terms[np.argsort(-X[k].toarray()[0])[:12]]
    out.append(dict(k=k,area=int(area[k]),n=int(len(idx)),terms=list(tt),titles=[C[i]['t'][:110] for i in top]))
np.save('build/labels.npy',lab); json.dump(dict(topics=out,area=area.tolist()),open('build/clusters.json','w'),ensure_ascii=False)
for a in range(16):
    print(f'\n##### AREA {a}')
    for o in out:
        if o['area']==a: print(f"[{o['k']}] n={o['n']} | {', '.join(o['terms'][:9])}\n   - "+'\n   - '.join(o['titles'][:4]))
