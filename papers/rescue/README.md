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
| VI-H ماتریس مختلط و m/K کم (مقدماتی) | پورت مختلط، OMP، ν=۰٫۶۶ (ρ=۵٪) با/بی‌هرس، لاگ هرس | `codes/complex/` (`cx.py`، `exp6.py`، `diag4.py`، `make_complex_table.py`) |
| VI-H، `tables/rho.tex` | ν=۰٫۶۶ روی شش سناریوی خود مقاله | `exp_rho_real.py` ← `results/rho_real.json` |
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

### آزمایش‌های مدل مختلط (بخش VI-H، مقدماتی)

```bash
cd papers/rescue/codes
python3 exp_rho_real.py                         # ~۱ دقیقه؛ ν=۱ در برابر ν=۰٫۶۶ روی شش سناریو ← results/rho_real.json
cd complex
python3 sanity.py > results/sanity.txt          # پورت مختلط در برابر کد اصلی روی مسئله‌های حقیقی DCT
python3 exp6.py pdft 0 5; python3 exp6.py pdft 5 8      # جدول `tables/complex.tex`: هر دستور باید زیر ~۵ دقیقه تمام شود
python3 exp6.py phase 0 6; python3 exp6.py phase 6 12   # (دو آرگومان آخر: بازه‌ی سلول‌ها) ← results/exp6_{pdft,phase}.json
python3 diag4.py > results/diag4.txt            # لاگ هرس روی سلول شکست
python3 make_complex_table.py                   # json ← ../../tables/complex.tex و rho.tex
```

- seedها: `exp6.py` و `diag4.py` روی ۶۰۰۰۰ به بعد (۴۰ seed)؛ `run_main.py` ۱۰۰۰۰+؛ `exp2.py` ۲۰۰۰۰+؛ `exp3.py` ۳۰۰۰۰+؛ `exp4.py` ۴۰۰۰۰+؛ `exp5.py` ۵۰۰۰۰+. `exp_rho_real.py` همان seedهای جدول ν را می‌گیرد.
- **ذخیره شده:** `results/rho_real.json`، `complex/results/{exp6_pdft,exp6_phase}.json`، `cell_*.json` (خروجی `run_main.py`، ۳۰ seed)، `sanity.txt`، `diag4.txt`. دوباره‌اجراکردنشان در این نشست همان اعداد قبلی را داد.
- **ذخیره نشده:** خروجی `exp2.py` تا `exp5.py` و `diag.py`/`diag2.py`/`diag3.py`. اینها ایده‌های ردشده را نشان می‌دهند (kick-start، threshold با مقیاس robust، forward با آزمون F) و در مقاله نیامده‌اند؛ با اجرای اسکریپت‌ها قابل بازتولیدند ولی لاگ همراهشان نیست. `diag.py` روی همان seedهای `run_main.py` اجرا شده است، یعنی اعدادش مقدار معتبر برای انتخاب پارامتر نیست.

## ۵. اوضاع فعلی (۵ دسامبر ۲۰۲۶)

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
9. ملاحظه‌ی اصلی: متن عددها دستی است (بخش ۲ همین فایل). جدول‌های جدید (`tables/complex.tex`، `tables/rho.tex`) از json ساخته می‌شوند، ولی عددهای متن بخش VI-H دستی‌اند.
10. **m/K کم (حدود ۴ و کمتر):** در بخش VI-H، با `ν=1` ثابت و K/N≈۵٪ و p=0.2، RESCUE در هیچ اجرا موفق نمی‌شود (OMP با K دقیق ۱۵ تا ۷۵٪). ν کوچک‌تر (ρ=۵٪، ν≈۰٫۶۶) همراه با هرس فقط در ۲۰ دسی‌بل کمک می‌کند و **روی شش سناریوی خود مقاله بدتر است (۵۱٫۱٪ در برابر ۷۶٫۹٪)**؛ پس به‌عنوان بهبود RESCUE نیامده است.
11. بخش VI-H فقط مقدماتی است: بردار تک، on-grid، N=1024، نویز مختلط گاوسی؛ بدون off-grid، coherence، ساختار چندکاربره/Kronecker، ورودی نویز خالص (مثبت کاذب)، و مقایسه‌ی معتبر با روش‌های بیزی (SBL ساده‌ای که امتحان شد رقابتی نبود و گزارش نشده؛ این حرفی دربارهٔ SBL نیست).
12. علت شکست هرس در سلول DFT با p=0.2 و ۱۰ دسی‌بل لاگ شده (`diag4.txt`)، ولی اینکه `a` کوچک‌تر برای ضریب مختلط کمک می‌کند **تست نشده**. استدلال «نسبت قله به leakage» در متن یک تخمین سرانگشتی است، نه اثبات.
13. پورت مختلط روی ۵۴ اجرای حقیقی با کد اصلی مقایسه شده: در ۳۶ اجرای نویزی خروجی و هزینه یکی است؛ در ۵ اجرای بدون نویز (با هرس) هزینه فرق دارد و علتش بررسی نشده.
14. کامپایل: بدون ارجاع تعریف‌نشده. هشدار «destination … duplicate ignored» قبلاً ۷ بار می‌آمد و حالا ۹ بار؛ بی‌ضرر بودنش بررسی نشده.

**IMAT-R:** مقاله‌ی جداست (`papers/imat-r/`) و هنوز نوشته نشده؛ فقط کدش آماده است.
