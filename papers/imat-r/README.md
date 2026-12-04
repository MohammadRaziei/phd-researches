# IMAT-R (SampTA 2027)

IMAT با گام Richardson وابسته به ساپورت: `λ_i = 1/(p + s − 2ps)`، `s = |S_{i−1}|/N`. مقاله مستقل است (به RESCUE اشاره‌ای ندارد).
**مهلت ارسال SampTA: ۳۱ ژانویه ۲۰۲۷** (محدودیت صفحه و قالب SampTA 2027 را چک نکرده‌ام؛ فعلاً IEEEtran conference، ۴ صفحه).

## ساخت PDF
```bash
cd papers/imat-r && latexmk -pdf main.tex     # فقط PDF؛ آزمایش اجرا نمی‌کند
```

## بازتولید آزمایش‌ها (از `codes/`)
```bash
cd papers/imat-r/codes
PYTHONPATH=. python3 exp_imatr.py rate    # ~۳ ثانیه   جدول ساپورت ثابت
PYTHONPATH=. python3 exp_imatr.py cost    # ~۴۱ ثانیه  جدول هزینه
PYTHONPATH=. python3 exp_imatr.py alpha   # ~۲ ثانیه   حساسیت به α
PYTHONPATH=. python3 exp_imatr.py image   # ~۲۳ ثانیه  تصویر Lena (نیاز به Pillow)
python3 make_tables.py                    # json ← ../tables/*.tex
```
همه قطعی‌اند. seed تنظیم ۱۰۰ تا ۱۰۷، seed آزمون ۴۰۰۰۰ تا ۴۰۰۱۹، ماسک‌های تصویر ۵۰۰۰۰ تا ۵۰۰۰۴.

## نقشه‌ی بخش ← کد
| مقاله | کد |
|---|---|
| الگوریتم ۱ (IMAT / IMAT-R) | `codes/imat_r.py`: `imat_r(prob, lam=...)` (`1.0`، `1.8`، `"richardson"`، `"exact"`) |
| گام بسته (۲) | `imat_r.richardson_step` |
| گام دقیق `2/(a+b)` (فقط تشخیصی، بدون شمارش) | `imat_r.spectral_edges` |
| سناریوها | `codes/scenarios.py` + `core.make_problem` |
| جدول ۱ (ساپورت ثابت) | `exp_imatr.py rate` |
| جدول ۲ (هزینه) | `exp_imatr.py cost`، خط‌پایه‌ها `codes/baselines.py` |
| جدول ۳ (α) | `exp_imatr.py alpha` |
| جدول ۴ (تصویر) | `exp_imatr.py image`، داده `codes/data/lena.bmp` |

## اوضاع فعلی
**نتیجه‌ها:** در ۶ سناریوی دقیقاً sparse بدون نویز، IMAT-R حدود ۵۷–۷۵٪ جفت‌های λ=1.8 و ۲۹–۳۹٪ جفت‌های λ=1 را لازم دارد.

**ضعف‌ها (همه در مقاله هست):**
1. روی تصویر IMAT-R بهتر نیست (۰٫۸ تا ۱٫۲ دسی‌بل پایین‌تر). علت بررسی نشده.
2. فرمول بسته اثبات ندارد و روی ساپورت low-pass بدشرط می‌تواند ناپایدار شود؛ safeguard نداریم.
3. بدون نویز و با توقف oracle؛ آستانه (T0, α) و قاعده‌ی توقف همچنان دستی‌اند.
4. موفقیت IMAT-R در S1b و S3a کمی کمتر است (۸۵٪ و ۹۰٪).
5. با شتاب‌دهی غیرخطی (arXiv:1906.01595) مقایسه نشده. متن کامل مقاله‌های مرتبط خوانده نشده و جست‌وجوی ادبیات کوتاه بود.
6. نام نویسندگان در `main.tex` فقط «Mohammad Raziei» است؛ خودت اصلاح کن.
7. عددهای داخل متن دستی‌اند؛ اگر آزمایش را دوباره اجرا کردی، متن را هم به‌روز کن.
