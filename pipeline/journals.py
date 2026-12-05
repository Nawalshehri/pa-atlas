import pandas as pd, requests, re, json
G={"الإدارة العامة":["S76877748","S169433491","S37623806","S201221823","S62375027","S106702950","S16140064","S63571029","S136809933","S5465880","S17185278","S128357121","S189395249","S162137778","S2735938357","S171234518","S108218269"],
"الموارد البشرية العامة":["S51277951","S38942948","S90998793"],
"المالية العامة":["S87681011","S184729184","S180492355","S2912564958","S178634671"],
"الإدارة الصحية":["S162934775","S160034077","S166753014","S105625036","S107551278","S2765002792","S4210209709","S155125020","S1650206","S192655146"],
"الحكومة الرقمية":["S201710173","S85921003","S4210232200"],"السياسات العامة":["S119514724","S76906069"]}
d=pd.read_csv('sjr_all.csv',sep=';',dtype=str)
print(len(d))
idx={}
for i,r in d.iterrows():
    for s in str(r.Issn).split(','):
        s=s.strip()
        if s and s!='-': idx[s]=r
out=[]
for g,ids in G.items():
    for sid in ids:
        s=requests.get("https://api.openalex.org/sources/"+sid,timeout=30).json()
        issns=[x.replace('-','') for x in (s.get('issn') or [])]
        r=next((idx[x] for x in issns if x in idx),None)
        q=sjr=cats=None
        if r is not None:
            qs=re.findall(r'\((Q\d)\)',str(r.Categories)); q=min(qs) if qs else r['SJR Best Quartile'] if 'SJR Best Quartile' in r else None
            sjr=r.SJR; cats=r.Categories
        out.append(dict(id=sid,name=s['display_name'].replace('&amp','&'),group=g,publisher=s.get('host_organization_name'),q=q,sjr=sjr,cats=cats))
        print(g,'|',out[-1]['name'],'|',q,'|',sjr)
json.dump(out,open('journals.json','w'),ensure_ascii=False,indent=1)
