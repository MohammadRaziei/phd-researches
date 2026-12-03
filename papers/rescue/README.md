# RESCUE (مقاله‌ی IEEE TSP)

مقاله‌ی RESCUE به‌صورت مستقل: **آستانه‌ی وابسته به باقی‌مانده + CG + stop_rel + هرس (اختیاری با فلگ)**، IMAT خالص (λ=1) فقط به‌عنوان مقایسه.
در متن هیچ اشاره‌ای به IMAT-R، گام Richardson، MAD یا آدرس کد نیست (طبق خواسته).

## ۱. ساختار پوشه

```
papers/rescue/
  main.tex            متن مقاله (قالب IEEEtran، ۲۳ صفحه)
  references.bib      مراجع
  tables/*.tex        جدول‌های مقاله (خروجی make_tables.py؛ main.tex با \input می‌خواندشان)
  codes/              همه‌ی کد
  README.md
```

## ۲. با `latexmk -pdf` چه چیزی ساخته می‌شود

```bash
cd papers/rescue
latexmk -pdf main.tex        # حدود ۳ ثانیه؛ bibtex را خودش اجرا می‌کند
latexmk -C                   # پاک کردن فایل‌های جانبی
```

- **فقط PDF را می‌سازد.** هیچ آزمایشی اجرا نمی‌کند: عددهای جدول‌ها از قبل در `tables/*.tex` هستند.
- نیاز دارد: `IEEEtran`، `cleveref`، `algorithms`/`algorithmicx`، `tikz` (روی Ubuntu: `apt install texlive-publishers texlive-science`).
- متن‌های داخل مقاله (مثلاً «۷۷٫۵٪» و «۵۹٫۳٪») **دستی** نوشته شده‌اند و از جدول‌ها خودکار نمی‌آیند. اگر آزمایش‌ها را دوباره اجرا کردی و عددها عوض شد، باید متن بخش Numerical Evaluation و abstract را هم دستی به‌روز کنی.

## ۳. نقشه‌ی «بخش مقاله ← کد»

همه‌ی کد در `codes/` است.

| بخش مقاله | چه چیزی | کد |
|---|---|---|
| II مدل و هزینه (جفت تبدیل) | تولید مسئله، شمارش جفت‌ها | `core.py`: `Problem`, `make_problem` |
| II IMAT / Algorithm 1 | IMAT خالص (λ=1، آستانه‌ی نمایی) | `rescue.py`: `imat` |
| III-A آستانه‌ی وابسته به باقی‌مانده | آستانه‌ی وابسته به باقی‌مانده | `rescue.py`: `rescue_core` (متغیر `kappa`) |
| III-B CG روی ساپورت | CG وقتی ساپورت تکرار شد | `core.py`: `cg_support`؛ استفاده در `rescue_core` |
| III-C توقف `stop_rel` | تغییر نسبی ضرایب < 0.01 | `rescue_core` (پایان حلقه) |
| III-D هرس / Algorithm 3 | هرس دسته‌ای + هرس دقیق با آزمون F | `rescue.py`: `prune` |
| Algorithm 2 (RESCUE) + فلگ | ورودی یکپارچه | `rescue.py`: `rescue(prob, do_prune=True)` |
| IV تحلیل | قضیه‌ها (فقط نظری) | کدی ندارد |
| VI-A سناریوها | تعریف S1a…S4 | `scenarios.py` (+ `make_problem`) |
| VI-C مقایسه‌ی اصلی | IMAT تنظیم‌شده، RESCUE، HTP، CGIHT-R | `exp_rescue.py`: `main_table`؛ خط‌پایه‌ها در `baselines.py` |
| VI-D ablation | آستانه (`thr`)، آستانه+CG (`thr+CG`)، RESCUE | `exp_rescue.py` (`run_method`) |
| VI-E K نامعلوم | CGIHT-R با K غلط | `exp_rescue.py`: `main_table` |
| VI-F پارامتر ν | | `exp_rescue.py`: `nu_scan` |
| VI-G ثابت هرس a | ۱۱ جفت (N,K) | `exp_rescue.py`: `grid_scan` |
| جدول‌های LaTeX | json ← tex | `make_tables.py` |
| پایه‌ی DCT/… | | `bases.py` |

### استفاده‌ی مستقیم از الگوریتم

```python
from core import make_problem
from rescue import rescue
pr = make_problem(N=1024, K=30, p=0.3, noise_snr_db=20, seed=0)
R = rescue(pr)                    # با هرس (پیش‌فرض)
R = rescue(pr, do_prune=False)    # بدون هرس: آستانه + CG + stop
R.c, R.info["stopped"], R.info["pairs"]
```
(از داخل `codes/` اجرا کن، یا `PYTHONPATH=codes`.)

## ۴. بازتولید آزمایش‌ها

```bash
cd papers/rescue/codes
PYTHONPATH=. python3 exp_rescue.py   # ~۲ دقیقه روی یک CPU؛ می‌نویسد results/{main,nu,grid}.json
python3 make_tables.py               # json ← ../tables/*.tex ؛ چند عدد را هم چاپ می‌کند
cd .. && latexmk -pdf main.tex
```

- محیط: Python 3 با numpy و scipy.
- همه چیز قطعی است. اجرای دوباره روی همین ماشین `results/*.json` را بایت‌به‌بایت یکسان داد.
- seedها: تنظیم IMAT روی ۱۰۰ تا ۱۰۷؛ مقایسه‌ی اصلی و ν روی ۲۰۰۰۰ تا ۲۰۰۳۹ (ν فقط ۲۰ تای اول)؛ مطالعه‌ی a روی ۳۰۰۰۰ به بعد.

## ۵. اوضاع فعلی (۴ دسامبر ۲۰۲۶)

**آماده:** متن کامل، همه‌ی جدول‌ها، کد و نتیجه‌ها، کامپایل بدون خطا و بدون ارجاع تعریف‌نشده.

**تحلیل‌های مهم:**
- RESCUE در ۷۲۰ اجرا ۷۷٫۵٪ موفق است؛ IMAT تنظیم‌شده ۵۹٫۳٪، HTP (با K و σ دقیق) ۶۶٫۵٪، CGIHT-R ۴۵٫۳٪.
- هزینه‌ی RESCUE بالاتر است (میانه ۵۷ جفت؛ IMAT ۴۰، HTP ۱۴). هرس حدود ۳٫۴ برابرش می‌کند.

**ضعف‌ها و کارهای باز (همه در بخش Limitations مقاله هم هست):**
1. S1c (بازه‌ی دامنه ۵۵ دسی‌بل): فقط ۱۹٪ موفقیت.
2. ۱۰ دسی‌بل و K/N بزرگ ضعیف‌اند.
3. `a=5` و `ν=1` روی همین خانواده‌ی سناریو انتخاب شده‌اند؛ تأیید روی خانواده‌ی دیگر لازم است.
4. هیچ تصویر یا داده‌ی واقعی نیست؛ فقط ۱بعدی، DCT، N ≤ 4096، نویز گاوسی.
5. اثبات همگرایی و اثبات هرس نداریم؛ تقریب `F̃` در هرس دسته‌ای تحلیل نشده.
6. مقایسه با GTST-α، FAHTP، CGHTP، CoSaMP/SP، FISTA هنوز نیست (در `baselines.py` فقط NIHT، HTP، CGIHT، CGIHT-R، AMP هست و در آزمایش‌ها HTP و CGIHT-R استفاده شده‌اند).
7. زمان اجرای واقعی (ثانیه) نداریم، فقط جفت تبدیل.
8. در مقاله، CGIHT-R با K غلط فقط موفقیت‌صفر نشان می‌دهد چون هرس ندارد؛ ممکن است داور بگوید خط‌پایه‌ی ضعیفی است.
9. ملاحظه‌ی اصلی: متن عددها دستی است (بخش ۲ همین فایل).

**IMAT-R:** مقاله‌ی جداست (`papers/imat-r/`) و هنوز نوشته نشده؛ فقط کدش آماده است.
