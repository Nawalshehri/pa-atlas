"""Write the atlas figures into README.md from data/meta.json and data/papers.json,
so no number is typed by hand. Run from the repository root: python3 pipeline/update_readme.py"""
import json, re, pathlib
root = pathlib.Path(__file__).resolve().parent.parent
M = json.loads((root / 'data/meta.json').read_text()); P = json.loads((root / 'data/papers.json').read_text())
n, j = len(P['t']), len(M['journals'])
core = sum(1 for x in M['journals'] if x.get('core')); ar = sum(1 for x in M['journals'] if x.get('arabic'))
y0, y1 = M['years']
block = (f"<!-- stats:start -->\n"
         f"| المؤشر | القيمة |\n|---|---|\n"
         f"| الدراسات | {n:,} |\n| المجلات | {j} ({core} متخصصة في الإدارة العامة، {ar} عربية) |\n"
         f"| الموضوعات | {len(M['topics'])} في {len(M['areas'])} مجالاً |\n| التغطية الزمنية | {y0}–{y1} (السنة الأخيرة غير مكتملة) |\n"
         f"| آخر تحديث للبيانات | {M['built']} |\n<!-- stats:end -->")
rd = root / 'README.md'
txt = re.sub(r'<!-- stats:start -->.*?<!-- stats:end -->', block, rd.read_text(), flags=re.S)
rd.write_text(txt); print(block)
