# codes

آزمایش مقایسه‌ی IMAT، Richardson-1، Richardson-2، Chebyshev و SA-IMAT (بخش Results مقاله). فقط به `numpy` و `scipy` نیاز دارد و به بقیه‌ی ریپو وابسته نیست.

| فایل | کار |
|---|---|
| `sa_imat.py` | چهار الگوریتم و درایور مشترک (شمارش جفت تبدیل، زمان، SNR) |
| `scenarios.py` | سناریوها (N=1024، DCT، ماسک برنولی)، seedهای tune و test |
| `stop_test.py` | آزمون قاعده‌ی توقف عملی (`solve(..., stop=True)`) روی ۲۰۰ seed تازه |
| `ablation.py`, `transfer_test.py` | حذف تک‌تک اجزای SA-IMAT؛ آزمون روی DFT و ماتریس متعامد تصادفی |
| `run_table.py` | tune کردن α برای IMAT/Richardson/Chebyshev، اجرای ۴۰ seed تازه، نوشتن جدول |
| `fig_spectrum.py` | شکل مدل طیفی در برابر مقادیر ویژه‌ی واقعی `F_S` (خروجی: `../article/fig_spectrum.pdf`) |
| `run_phase.py`, `fig_phase.py`, `phase_results.json` | نمودار فاز: موفقیت روی شبکه‌ی `p × K/m` (۴۸ خانه، ۲۰ seed، پارامتر رقبا در هر خانه tune می‌شود)؛ خروجی `../article/fig_phase.pdf` |
| `fig_examples.py` | شکل نمونه‌ی ورودی/خروجی برای هر سناریو (seed اول تست، بدون انتخاب)؛ خروجی `../article/fig_examples.pdf` |
| `baselines.py`, `run_baselines.py` | روش‌های بدون نیاز به K (FISTA با continuation، AMP، SL0) و مقایسه‌ی آن‌ها با IMAT و SA-IMAT؛ پارامترهای همه جز SA-IMAT برای هر سناریو tune می‌شوند |
| `results_baselines.md`, `.csv`, `_table.tex` | خروجی مقایسه‌ی بالا (پارامترهای tune‌شده در `.csv`) |
| `results.md`, `results.csv`, `results_table.tex` | خروجی آخرین اجرا (جدول مقاله `\input` همین `.tex` است) |

اجرا (حدود ۴۰ ثانیه، یک هسته): `python run_table.py` یا برای چند سناریو `python run_table.py S1b H2`.

نکته‌ها:
- یک تکرار = یک جفت تبدیل (یک `A` و یک `AH`)؛ درایور تعداد فراخوانی‌ها را می‌شمارد و assert می‌کند که این برابر ۱ است. پس «تعداد تکرار» و «تعداد جفت» یک عدد هستند.
- هدف SNR (۴۰ دسی‌بل، یا SNR نویز منهای ۵ برای N10 و N30) با ضرایب واقعی سنجیده می‌شود، یعنی oracle است و قاعده‌ی توقف نیست.
- SNR$_{60}$ بعد از ۶۰ تکرار بدون توقف است؛ اگر تکرار بعد از رسیدن به هدف واگرا شود عدد خیلی پایین (حتی منفی) می‌شود.
- زمان فقط حلقه‌ی تکرار است (بدون محاسبه‌ی SNR) و کمینه‌ی ۳ اجرای یکسان.
- بخش «PSNR»: سناریوهای تصویر در این جدول نیستند؛ برای سیگنال‌های تنک یک‌بعدی از SNR ضرایب استفاده می‌شود.
