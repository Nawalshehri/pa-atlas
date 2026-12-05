import requests, json, time
J=json.load(open('journals.json'))
have={w['id']:w for w in json.load(open('raw.json'))}
srcs={w['primary_location']['source']['id'].split('/')[-1] for w in have.values() if w.get('primary_location') and w['primary_location'].get('source')}
sel="id,doi,title,publication_year,authorships,primary_location,abstract_inverted_index,cited_by_count,keywords,open_access,language,topics"
for j in J:
    sid=j['id']
    if sid in srcs: continue
    page=1
    while True:
        for a in range(5):
            try:
                r=requests.get("https://api.openalex.org/works",params={"filter":f"primary_location.source.id:{sid},publication_year:2016-2026,type:article","per-page":200,"page":page,"select":sel},timeout=60); r.raise_for_status(); r=r.json(); break
            except Exception as e: print("retry",str(e)[:80]); time.sleep(3)
        for w in r["results"]: have[w["id"]]=w
        if page*200>=r["meta"]["count"]: break
        page+=1
    print(j['name'],len(have),flush=True)
keep={j['id'] for j in J}
out=[w for w in have.values() if w.get('primary_location') and w['primary_location'].get('source') and w['primary_location']['source']['id'].split('/')[-1] in keep]
json.dump(out,open("raw.json","w")); print("TOTAL",len(out))
