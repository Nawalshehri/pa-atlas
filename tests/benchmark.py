"""Search benchmark: share of the top-20 results that name the queried concept (title/keywords/visible text).
Usage: SITE=<dir> python3 benchmark.py"""
import sys, json, re, time; sys.path.insert(0, '/home/claude/pa_atlas/tests')
from harness import open_site
from playwright.sync_api import sync_playwright
B = [  # query, regex that a relevant result's visible text must match
 ("الفساد الإداري", r"corrupt|bribe|فساد|integrity|rent.seek|clientel|patronage"),
 ("administrative corruption", r"corrupt|bribe|فساد|integrity|rent.seek|clientel|patronage"),
 ("القيادة التحويلية", r"transformational|التحويلية"),
 ("transformational leadership", r"transformational"),
 ("الدافعية للخدمة العامة", r"public service motivation|\bPSM\b|الدافعية|motivation"),
 ("public service motivation", r"public service motivation|\bPSM\b"),
 ("العبء الإداري", r"administrative burden|burden|العبء"),
 ("administrative burden", r"burden"),
 ("القيمة العامة", r"public value|القيمة العامة"),
 ("public value", r"public value"),
 ("بيروقراطية المستوى الميداني", r"street.level|frontline|front.line|الميداني"),
 ("street-level bureaucracy", r"street.level|frontline|front.line"),
 ("الحوكمة التعاونية", r"collaborat|التعاونية"),
 ("collaborative governance", r"collaborat"),
 ("الموارد البشرية الخضراء", r"green|الخضراء"),
 ("green human resource management", r"green"),
 ("البيروقراطية التمثيلية", r"representative bureaucracy|representation|التمثيلية"),
 ("representative bureaucracy", r"representative|representation"),
 ("الثقة التنظيمية", r"trust|الثقة"),
 ("organizational trust", r"trust"),
 ("الموازنة القائمة على الأداء", r"performance.based budget|performance budget|budget"),
 ("performance budgeting", r"budget"),
 ("الالتزام التنظيمي", r"organizational commitment|commitment|الالتزام"),
 ("organizational commitment", r"commitment"),
 ("الخصخصة", r"privati|الخصخصة|contracting out|outsourc"),
 ("privatization", r"privati|contracting out|outsourc"),
 ("الحوكمة الرقمية", r"digital|e-gov|electronic|الرقمية|الإلكترونية"),
 ("digital governance", r"digital|e-gov|electronic"),
 ("العمل عن بعد", r"telework|remote|work from home|telecommut|عن بعد"),
 ("telework", r"telework|remote|work from home|telecommut"),
 ("employee voice", r"voice"),
 ("employee engagement", r"engagement"),
 ("القيادة الموزعة", r"distributed|shared leadership|الموزعة"),
 ("whistleblowing", r"whistle"),
 ("الشفافية", r"transparen|الشفافية|open government|disclosure"),
]
with sync_playwright() as p:
    b, pg, srv = open_site(p); res = []
    for q, rx in B:
        t0 = time.time(); pg.fill('#q', q); pg.click('#searchForm button'); pg.wait_for_timeout(1800)
        m = pg.query_selector('#more')
        if m and m.is_visible(): m.click(); pg.wait_for_timeout(300)
        arts = pg.eval_on_selector_all('#results article', 'e=>e.slice(0,20).map(x=>x.innerText)')
        r = re.compile(rx, re.I); hit = sum(1 for a in arts if r.search(a))
        p10 = sum(1 for a in arts[:10] if r.search(a))
        res.append((q, p10, hit, len(arts)))
        print(f"{q:38s} P@10={p10:2d}/10  P@20={hit:2d}/{len(arts)}", flush=True)
    print('MEAN P@10 = %.2f   MEAN P@20 = %.2f' % (sum(r[1] for r in res)/len(res)/10, sum(r[2] for r in res)/sum(r[3] for r in res)))
    b.close(); srv.shutdown()
