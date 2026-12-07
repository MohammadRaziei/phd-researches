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
| VI-H، `tables/adapt.tex` | ν وابسته به چگالی p (مدل مختلط، seed تازه) | `codes/complex/exp7.py` ← `complex/results/exp7_*.json` |
| VI-H، `tables/adapt_real.tex` | همان ν(p) روی شش سناریوی مقاله، seed تازه | `exp_adapt_real.py` ← `results/adapt_real.json` |
| VI-H، `tables/half.tex` و `half2.tex` | ν=۱/√۲ و a=۲٫۵ برای ضریب مختلط (seed تازه؛ N=۲۰۴۸ و p=۰٫۱۵) | `codes/complex/exp10.py`، `exp11.py` ← `complex/results/exp10.json`، `exp11.json` |
| VI-H، `tables/real_half.tex` | همان ثابت‌های مختلط (ν=۱/√۲، a=۲٫۵) روی شش سناریوی **حقیقی** مقاله، seed تازه | `exp_real_half.py` ← `results/real_half.json` |
| VI-H، `tables/aval.tex` | ثابت هرس a=۲٫۵ برای ضریب مختلط (انتخاب روی ۲۰ seed، اعتبارسنجی روی ۴۰ seed تازه) | `codes/complex/exp9.py` ← `complex/results/exp9_{select,validate}.json` |
| VI-H، متن | سقف m/2 قبل از هرس (کمکی نکرد) | `codes/exp_cap_real.py` ← `results/cap_real.json`، `complex/exp8.py` ← `complex/results/exp8_*.json` |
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
python3 exp_real_half.py                        # ~۴ دقیقه؛ ثابت‌های مختلط روی شش سناریوی حقیقی ← results/real_half.json
python3 exp_adapt_real.py                       # ~۱ دقیقه؛ ν=۱ در برابر ν(p) روی شش سناریو (seed تازه) ← results/adapt_real.json
cd complex
python3 sanity.py > results/sanity.txt          # پورت مختلط در برابر کد اصلی روی مسئله‌های حقیقی DCT
python3 exp6.py pdft 0 5; python3 exp6.py pdft 5 8      # جدول `tables/complex.tex`: هر دستور باید زیر ~۵ دقیقه تمام شود
python3 exp6.py phase 0 6; python3 exp6.py phase 6 12   # (دو آرگومان آخر: بازه‌ی سلول‌ها) ← results/exp6_{pdft,phase}.json
python3 exp7.py pdft 0 5; python3 exp7.py pdft 5 8      # ν(p) روی مدل مختلط ← results/exp7_pdft.json
python3 exp7.py phase 0 3; python3 exp7.py phase 3 8; python3 exp7.py phase 8 12   # ← results/exp7_phase.json
python3 exp8.py pdft 0 3; python3 exp8.py pdft 3 6; python3 exp8.py pdft 6 8   # a=2.5 و سقف m/2 (هر سلول تا ~۲ دقیقه)
python3 exp9.py select 0 2   # ... تا ۱۲؛ ۲ سلول در هر بار   ← results/exp9_select.json (۲۰ seed)
python3 exp9.py validate 2.5 0 2   # ... تا ۱۲  ← results/exp9_validate.json (۴۰ seed تازه)
python3 exp10.py 0 3; python3 exp10.py 3 6; python3 exp10.py 6 9; python3 exp10.py 9 12   # ν=۱/√۲ و a=۲٫۵ ← results/exp10.json
python3 exp11.py 0 1; python3 exp11.py 1 4; python3 exp11.py 4 8                          # N=۲۰۴۸ و p=۰٫۱۵ ← results/exp11.json
python3 diag4.py > results/diag4.txt            # لاگ هرس روی سلول شکست
python3 make_complex_table.py                   # json ← ../../tables/complex.tex و rho.tex
```

- seedها: `exp6.py` و `diag4.py` روی ۶۰۰۰۰ به بعد (۴۰ seed)؛ `exp7.py` روی ۷۰۰۰۰ به بعد (۴۰ seed)؛ `exp_adapt_real.py` روی ۵۰۰۰۰ تا ۵۰۰۱۹؛ `exp8.py` روی ۸۰۰۰۰+ و `exp_cap_real.py` روی ۸۰۰۰۰ تا ۸۰۰۱۹؛ `exp9.py` انتخاب روی ۹۰۰۰۰ تا ۹۰۰۱۹ و اعتبارسنجی روی ۹۱۰۰۰ تا ۹۱۰۳۹؛ `exp10.py` روی ۹۲۰۰۰ تا ۹۲۰۳۹؛ `exp11.py` روی ۹۳۰۰۰ تا ۹۳۰۳۹؛ `exp_real_half.py` روی ۹۴۰۰۰ تا ۹۴۰۱۹؛ `run_main.py` ۱۰۰۰۰+؛ `exp2.py` ۲۰۰۰۰+؛ `exp3.py` ۳۰۰۰۰+؛ `exp4.py` ۴۰۰۰۰+؛ `exp5.py` ۵۰۰۰۰+. `exp_rho_real.py` همان seedهای جدول ν را می‌گیرد.
- **ذخیره شده:** `results/rho_real.json`، `results/adapt_real.json`، `results/cap_real.json`، `results/real_half.json`، `complex/results/{exp6,exp7,exp8}_{pdft,phase}.json`، `complex/results/exp9_{select,validate}.json`، `exp10.json`، `exp11.json`، `cell_*.json` (خروجی `run_main.py`، ۳۰ seed)، `sanity.txt`، `diag4.txt`. دوباره‌اجراکردنشان در این نشست همان اعداد قبلی را داد.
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
10b. **ν وابسته به چگالی** ν(p)=min{1, √(p/((1−p)ρ))/√(2 ln N)} با ρ=۵٪ (همراه با هرس): در مدل مختلط، p=0.2 و ۲۰ دسی‌بل از ۰٪ به ۸۷٫۵٪ (DFT) و ۹۷٫۵٪ (فاز تصادفی) می‌رسد؛ روی شش سناریوی مقاله ۷۸٫۹٪ در برابر ۷۷٫۵٪ (۱۱ اجرا فقط ν(p) و ۶ اجرا فقط ν=۱؛ از نظر آماری قابل‌تشخیص نیست). **همه‌جا بهتر نیست:** S3a از ۹۸٫۳ به ۹۱٫۷، و دینامیک ۲۰dB با p=0.2 از ۲۰٪ به ۷٫۵٪ می‌رود؛ در ۱۰ دسی‌بل با p=0.2 حل نمی‌شود (۷٫۵٪ و ۰٪)؛ برای p=0.15 ν(p)=۰٫۵۰ می‌شود و هرس شکست می‌خورد؛ بدون هرس قابل‌استفاده نیست؛ به سقف K/N نیاز دارد. شکل قاعده و ρ بعد از آزمایش‌های قبلی انتخاب شد، فقط ارزیابی روی seed تازه بود، و هیچ قاعدهٔ دیگری امتحان نشد. جزو RESCUE تعریف‌شده در مقاله نیست.
10c. **ثابت هرس برای ضریب مختلط:** a=۲٫۵ (استدلال درجهٔ آزادی ۲ در برابر ۱، بدون اثبات) روی ۴۰ seed تازه و ۱۲ سلول میانگین ۶۴٫۶٪ در برابر ۵۸٫۵٪ برای a=۵ می‌دهد؛ در ۶ سلول بهتر، ۵ برابر، ۱ سلول بدتر (DFT، p=۰٫۲، ۲۰dB: ۹۰ در برابر ۹۵). بیشترِ بهبود از یک سلول است (DFT، p=۰٫۲، ۱۰dB: ۵۰ در برابر ۷٫۵). انتخاب نزدیک لبه است (a=۲ و ۱٫۵ بدتر؛ a=۳ تقریباً هم‌رتبه). فقط برای ضریب مختلط؛ روی داده حقیقی مطالعهٔ خود مقاله نشان می‌دهد a کوچک‌تر بد است (a=۳ ← ۷۵٪)، پس سناریوهای مقاله تغییر نمی‌کنند. سقف m/2 قبل از هرس **کمکی نکرد** (در p=۰٫۲ و ۲۰dB بدتر شد؛ در p=۰٫۱۵ support به ۱ می‌رسد؛ روی سناریوهای مقاله در ۳۴ از ۳۶۰ اجرا فعال شد و هیچ نتیجه‌ای را عوض نکرد). سلول‌های p=۰٫۱۵ و دینامیک ۲۰dB با p=۰٫۲ در ۱۰dB هنوز حل نشده‌اند.
10d. **تصحیح مختلط: ν=۱/√۲ و a=۲٫۵ (هر دو تقسیم بر ۲ یا √۲):** از استدلال «نویز مختلط ۲ درجه آزادی دارد» می‌آید (max نویز مختلط ≈ s√(ln N) در برابر s√(2 ln N) برای حقیقی). **توضیح بعد از واقعه است:** بعد از دیدن اینکه ν بین ۰٫۶۶ و ۰٫۷۸ کمک می‌کرد ساخته شد؛ فقط خود دو مقدار قبل از اجرای seed تازه ثابت شدند. میانگین ۱۲ سلول (seed ۹۲۰۰۰+): ثابت‌های اصلی ۴۱٫۰٪، ν=۱/√۲ با a=۵ ۶۳٫۳٪، هر دو تصحیح ۷۹٫۰٪، ν(p) با a=۲٫۵ ۶۴٫۸٪. در هیچ سلولی از ثابت‌های اصلی بدتر نیست؛ از ν(p) فقط در یک سلول (۹۵ در برابر ۱۰۰). در p=۰٫۲ با دامنهٔ یکنواخت: ۹۷٫۵ و ۱۰۰ (۲۰dB) و ۸۰ و ۶۵ (۱۰dB) در برابر ۰٪. N=۲۰۴۸: ۱۰۰/۱۰۰/۱۰۰/۸۵ در برابر ۹۷٫۵/۶۵/۰/۰. p=۰٫۱۵ در ۲۰dB: ۶۷٫۵ و ۳۰٪؛ در ۱۰dB هنوز ۰٪. دینامیک ۲۰dB در ۱۰dB (۱۷٫۵ و ۲٫۵) هنوز بد است. تست‌نشده: off-grid، ماتریس coherent، K/N دیگر، نویز غیرگاوسی. روی داده حقیقی ثابت‌ها همان ν=۱ و a=۵ می‌مانند. جزو RESCUE تعریف‌شده در مقاله نیست.
10e. **همان ثابت‌های مختلط روی شش سناریوی حقیقی (seed ۹۴۰۰۰+، ۳۶۰ اجرا):** ν=۱ و a=۵ ← ۷۶٫۱٪؛ a=۲٫۵ ← ۵۷٫۲٪؛ ν=۱/√۲ ← ۷۰٫۳٪؛ هر دو ← ۳۵٫۶٪. پس برای داده حقیقی نباید نصف شوند و سناریوهای مقاله با تصحیح مختلط **بهتر نمی‌شوند** (فقط عقب نرفته‌اند: ۷۶٫۱ تا ۷۷٫۵٪ در seedهای مختلف). قاعده: حقیقی ← ν=۱، a=۵؛ مختلط ← ν=۱/√۲، a=۲٫۵ (`cx.default_constants`؛ فقط جفت مختلط روی مدل‌های on-grid تک‌بردار تست شده).
11. بخش VI-H فقط مقدماتی است: بردار تک، on-grid، N=1024، نویز مختلط گاوسی؛ بدون off-grid، coherence، ساختار چندکاربره/Kronecker، ورودی نویز خالص (مثبت کاذب)، و مقایسه‌ی معتبر با روش‌های بیزی (SBL ساده‌ای که امتحان شد رقابتی نبود و گزارش نشده؛ این حرفی دربارهٔ SBL نیست).
12. علت شکست هرس در سلول DFT با p=0.2 و ۱۰ دسی‌بل لاگ شده (`diag4.txt`)، ولی اینکه `a` کوچک‌تر برای ضریب مختلط کمک می‌کند **تست نشده**. استدلال «نسبت قله به leakage» در متن یک تخمین سرانگشتی است، نه اثبات.
13. پورت مختلط روی ۵۴ اجرای حقیقی با کد اصلی مقایسه شده: در ۳۶ اجرای نویزی خروجی و هزینه یکی است؛ در ۵ اجرای بدون نویز (با هرس) هزینه فرق دارد و علتش بررسی نشده.
14. کامپایل: بدون ارجاع تعریف‌نشده. هشدار «destination … duplicate ignored» قبلاً ۷ بار می‌آمد و حالا ۹ بار؛ بی‌ضرر بودنش بررسی نشده.

**IMAT-R:** مقاله‌ی جداست (`papers/imat-r/`) و هنوز نوشته نشده؛ فقط کدش آماده است.
