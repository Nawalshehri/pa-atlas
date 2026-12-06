import json,re,numpy as np,sys
sys.path.insert(0,'build')
C=json.load(open('build/corpus.json'));L=np.load('build/labels.npy');E=np.load('build/emb.npy')
EN=r"administrative law|judicial review|administrative courts?|administrative justice|administrative procedures? act|administrative adjudicat|administrative tribunal|due process|administrative judges?|\bchevron\b|rule of law|legal accountability|courts? and (the )?(administrative|bureaucra|agenc|public admin)|\bjudiciar|litigation against"
AR=r"القانون الإداري|القضاء الإداري|ديوان المظالم|القرار الإداري|القرارات الإدارية|العقود الإدارية|العقد الإداري|التأديب|دعوى الإلغاء|الضبط الإداري|المحاكمة الإدارية|السلطة التقديرية|التظلم|إلغاء الأنظمة|الاختصاص التشريعي|المجلس الأعلى للقضاء|الوظيفة العامة|الممكنات القانونية|الموظف العام في النظام"
RT=re.compile(EN+'|'+AR,re.I)
RA=re.compile(r"administrative law|judicial review|administrative court|administrative justice|administrative procedure act",re.I)
sel=[]
for i,c in enumerate(C):
    t=c['t']; a=c.get('a') or ''
    if (RT.search(t) and not re.search(r'IPSASB|cannabis|marijuana|^Interfaces|GAGAS',t,re.I)) or len(RA.findall(a))>=2: sel.append(i)
mu=E.mean(0); X=E-mu; X/=np.linalg.norm(X,axis=1,keepdims=True)
cen=X[sel].mean(0); cen/=np.linalg.norm(cen); sim=X@cen
SEM=re.compile(r'\blaw\b|legal|court|judic|statut|constitution|قانون|نظام|قضا|تشريع',re.I)
extra=[i for i in np.argsort(-sim)[:400] if i not in set(sel) and sim[i]>=float(sys.argv[2] if len(sys.argv)>2 else 0.55) and SEM.search(C[i]['t'])]
print('extra',len(extra))
for i in extra[:40]: print(' +',round(float(sim[i]),2),C[i]['t'][:100])
sel+=extra
print(len(sel))
if len(sys.argv)>1 and sys.argv[1]=='save':
    L[sel]=108; np.save('build/labels.npy',L); print('saved')
else:
    import random; random.seed(1)
    for i in random.sample(sel,min(45,len(sel))): print(C[i]['t'][:110])
