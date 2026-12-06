import requests,json,time
J=json.load(open('journals.json')); out={}
for j in J:
    page=1
    while True:
        for a in range(4):
            try:
                d=requests.get('https://api.openalex.org/works',params={'filter':f"primary_location.source.id:{j['id']},publication_year:2016-2026,type:article",'per-page':200,'page':page,'select':'id,biblio,authorships'},timeout=60).json(); break
            except Exception as e: time.sleep(3)
        for w in d['results']:
            b=w.get('biblio') or {}
            cc=sorted({c for a in (w.get('authorships') or []) for c in (a.get('countries') or [])})
            out[w['id'].split('/')[-1]]=[b.get('volume') or '',b.get('issue') or '',b.get('first_page') or '',b.get('last_page') or '',cc]
        if page*200>=d['meta']['count']: break
        page+=1
json.dump(out,open('build/biblio.json','w')); print(len(out))
