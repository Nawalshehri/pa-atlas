import json,re,html
raw=json.load(open('raw.json')); J={j['id']:j for j in json.load(open('journals.json'))}
def abs_(ii):
    if not ii: return ''
    pos=[]
    for w,ps in ii.items():
        for p in ps: pos.append((p,w))
    return ' '.join(w for _,w in sorted(pos))
bad=re.compile(r'^(book review|erratum|corrigendum|correction|issue information|editorial|reviewer|acknowledg|in memoriam|retraction|front matter|back matter|index to volume|table of contents|call for papers)',re.I)
out=[]
for w in raw:
    t=html.unescape((w.get('title') or '').strip())
    if not t or bad.match(t): continue
    a=html.unescape(abs_(w.get('abstract_inverted_index')))
    a=re.sub(r'^(abstract|summary)[:\s]+','',a,flags=re.I).strip()
    sid=w['primary_location']['source']['id'].split('/')[-1]
    lic=(w['primary_location'].get('license') or '')
    au=[x['author']['display_name'] for x in (w.get('authorships') or [])][:12]
    out.append(dict(id=w['id'].split('/')[-1],t=t,a=a,y=w['publication_year'],j=sid,au=au,doi=(w.get('doi') or ''),c=w.get('cited_by_count',0),lic=lic,
        kw=[k['display_name'] for k in (w.get('keywords') or [])][:6],oa=(w.get('open_access') or {}).get('oa_url') or ''))
print(len(out), sum(1 for o in out if len(o['a'])>200))
json.dump(out,open('build/corpus.json','w'),ensure_ascii=False)
