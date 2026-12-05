# أطلس أبحاث الإدارة العامة | Public Administration Research Atlas

**الموقع:** https://nawalshehri.github.io/pa-atlas/

مكتبة بحثية متخصصة في الإدارة العامة وفروعها: الموارد البشرية العامة، والمالية العامة، والإدارة الصحية، والحكومة الرقمية، والسياسات العامة، والقطاع غير الربحي. تضم أكثر من 24 ألف ورقة محكّمة منشورة في 44 مجلة رائدة (2016–2026)، ويمكن البحث فيها بالعربية أو الإنجليزية.

## ما الذي يميزها؟

- **بحث بالكلمات المفتاحية وبالمعنى:** تظهر أولاً الأوراق التي تتناول المصطلح الذي كتبته تحديداً، ثم الأوراق القريبة من موضوعك في المعنى، بالعربي أو الإنجليزي.
- **نتائج متخصصة فقط:** كل النتائج من مجلات الإدارة العامة وفروعها.
- **تصنيف المجلات:** يظهر ربع المجلة (Q1–Q3) حسب SCImago على كل ورقة، مع إمكانية الفلترة به.
- **شجرة موضوعات وخريطة تفاعلية:** 92 موضوعاً في 15 مجالاً، لاكتشاف الموضوعات المزدحمة والفجوات البحثية.
- **أدوات للباحث:** أوراق مشابهة، ونسخ المرجع بصيغة APA، وروابط النص الكامل المجاني عند توفره.

## مصادر البيانات

| البيانات | المصدر |
|---|---|
| الأوراق (العنوان، المؤلفون، السنة، الاستشهادات) | [OpenAlex](https://openalex.org) (CC0) |
| أرباع المجلات | [SCImago Journal Rank](https://www.scimagojr.com) 2025 |
| البحث بالكلمات المفتاحية | مطابقة المصطلحات مع قاموس عربي-إنجليزي لمصطلحات الإدارة العامة |
| البحث بالمعنى | نموذج `multilingual-e5-small` يعمل داخل المتصفح |

تُعرض الملخصات كاملة فقط للأوراق المنشورة بتراخيص Creative Commons. أما بقية الأوراق فيوصل رابطها إلى ملخصها في موقع الناشر.

## التحديث السنوي

سكربتات بناء البيانات في مجلد `pipeline/`:

1. `fetch.py`: سحب الأوراق من OpenAlex
2. `journals.py`: مطابقة المجلات مع ملف SCImago
3. `corpus.py`: تنظيف البيانات
4. `embed.py`: التمثيل الدلالي
5. `cluster.py`: تجميع الموضوعات
6. `export.py`: إخراج ملفات الموقع

## الاستشهاد

AlShehri, N. (2026). *Public Administration Research Atlas* [Online research library]. https://nawalshehri.github.io/pa-atlas/

---

**English:** A specialized research library for public administration: 24,500 peer-reviewed articles from 44 leading journals (2016–2026), with cross-lingual (Arabic/English) semantic search, SJR quartiles, a topic hierarchy and an interactive map. Built on OpenAlex data and SCImago rankings; runs entirely in the browser on GitHub Pages.
