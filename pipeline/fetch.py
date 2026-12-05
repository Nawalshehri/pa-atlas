import requests, json, time
ids="S76877748|S169433491|S37623806|S201221823|S62375027|S106702950|S16140064|S201710173|S87681011|S63571029|S90998793|S136809933|S51277951|S189395249|S128357121|S76906069|S119514724|S5465880|S17185278|S162934775|S85921003|S38942948|S162137778|S4210232200".split("|")
sel="id,doi,title,publication_year,authorships,primary_location,abstract_inverted_index,cited_by_count,keywords,open_access,language,topics"
out={}
for sid in ids:
    page=1
    while True:
        for a in range(5):
            try:
                r=requests.get("https://api.openalex.org/works",params={"filter":f"primary_location.source.id:{sid},publication_year:2016-2026,type:article","per-page":200,"page":page,"select":sel,"sort":"publication_year:desc"},timeout=60); r.raise_for_status(); r=r.json(); break
            except Exception as e: print("retry",str(e)[:80]); time.sleep(3)
        for w in r["results"]: out[w["id"]]=w
        if page*200>=r["meta"]["count"]: break
        page+=1
    print(sid,len(out),flush=True)
json.dump(list(out.values()),open("raw.json","w"))
print("DONE",len(out))
