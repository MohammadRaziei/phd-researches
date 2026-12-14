# RESCUE — کد و آزمایش‌های مقاله

پیاده‌سازی تمیز **RESCUE** (بازسازی سیگنال sparse از نمونه‌های گمشده، بدون دانستن K و σ)، به‌علاوه‌ی IMAT و سه روش مقایسه (NIHT, HTP, CGIHT-R)، آزمایش‌های مقاله و تولید خودکار شکل‌ها، جدول‌ها و عددهای متن.
مقاله: `../article/main_rescue.tex`.

## الگوریتم‌ها

| اسم در مقاله و کد | چی هست | تابع |
|---|---|---|
| `IMAT` | IMAT با آستانه‌ی نمایی | `rescue_lib.imat` |
| `RESCUE-C` | فقط هسته: آستانه ∝ نُرم residual، CG روی support، توقف با تغییر نسبی ضرایب | `rescue_lib.rescue_c` |
| `RESCUE-1P` | هسته + stepwise refinement (backward elimination با F-test، forward growth)، یک پاس | `rescue_lib.rescue_1p` |
| `RESCUE` | دو پاس؛ پاس دوم با `β*(ρ)` از کسر انرژی توضیح‌داده‌نشده | `rescue_lib.rescue` |
| `NIHT`, `HTP`, `CGIHT-R` | روش‌های مقایسه، با K و σ دقیق | `rescue_lib.niht / htp / cgiht_restarted` |

اسم‌های `RESCUE-C` و `RESCUE-1P` انتخاب من برای دو الگوریتمِ قبل از نسخه‌ی نهایی هستن. برای عوض کردنشون: در `article/main_rescue.tex` فقط ماکروهای `\RescueC` و `\RescueOneP`، و در کد رشته‌های `RESCUE-C` / `RESCUE-1P` (در `experiments.py` و `make_report.py`).

تطبیق با پیش‌نویس قبلی (`papers/rescue/codes`): `rescue2.rescue2` = `RESCUE`، `rescue2.rescue2(beta_min=1.0)` = `RESCUE-1P`، `rescue2._core(prob, 1.0)` = `RESCUE-C`. نسخه‌ی اول (`rescue.py`) و `rescue3.py` (f(x)، event-driven، gateهای H) تو این پوشه نیستن.
اسم سناریوها: `S1…S6` = `S1a, S1b, S1c, S3a, S3b, S4`، و `H1…H3` = `p.15 K30, p.3 K70, p.7 K30` (فیلد `legacy` در `rescue_lib/scenarios.py`).

## ساختار

```
codes/
  rescue_lib/        کتابخانه
    problem.py         مدل y = M Ψ D c + w، Problem، شمارش جفت‌ تبدیل‌ها
    bases.py           DCT, DHT, Hadamard, random orthogonal
    cg.py              CG روی support
    imat.py            IMAT
    rescue.py          RescueConfig، RESCUE-C / RESCUE-1P / RESCUE، Refine، f و β*
    baselines.py       NIHT, HTP, CGIHT, CGIHT-R
    metrics.py         معیار موفقیت و oracle
    scenarios.py       سناریوهای S1–S6 و H1–H3
  experiments.py     درایور آزمایش‌ها (یک زیردستور برای هر آزمایش)
  make_report.py     results/*.json  →  ../article/{figures,tables}
  tests/             تست‌ها
  results/           خروجی خام آزمایش‌ها (JSON)
```

## نصب

```bash
pip install -r requirements.txt
```
(نسخه‌هایی که با آن‌ها اجرا شد: Python 3.12.3، numpy 2.5.4، scipy 1.18.1، matplotlib 3.11.2.)

## اجرا

از داخل `codes/`:

```bash
python experiments.py quality --scenarios S1 S2 S3     # ~19 s  (موفقیت، جفت‌ها، زمان؛ ۸ سطح SNR، ۴۰ seed)
python experiments.py quality --scenarios S4 S5 S6     # ~21 s
python experiments.py quality --scenarios H1 H2 H3     # ~26 s
python experiments.py noisefree                        # ~5 s   (بازیابی دقیق support، بدون نویز)
python experiments.py speed                            # ~9 s   (جفت‌های لازم تا رسیدن به 40 dB، بدون نویز)
python experiments.py scaling                          # ~2 s   (N = 1024 … 65536)
python experiments.py rho                              # ~3 s   (توزیع ρ بعد از پاس اول)
python experiments.py traces                           # <1 s   (SNR بر حسب جفت‌ها)
python make_report.py                                  # ~3 s   (شکل‌ها، جدول‌ها، numbers.tex)
python -m pytest tests -q                              # ~1 s
```
زمان‌ها روی یک هسته‌ی یک ماشین اندازه‌گیری شدن و کل خط لوله حدود ۹۰ ثانیه طول می‌کشه. هر زیردستور یک فایل در `results/` می‌نویسه: `quality_<سناریو>.json`، `noisefree.json`، `speed.json`، `scaling.json`، `rho.json`، `traces.json`. `make_report.py` فقط این فایل‌ها رو می‌خونه و چیزی شبیه‌سازی نمی‌کنه.
با `--levels 40 20 free` و `--seeds 10` می‌شه `quality` رو کوچک‌تر اجرا کرد (`free` = بدون نویز؛ فقط برای روش‌هایی که K و σ لازم ندارن معنی داره).

## خروجی‌ها

- `../article/figures/`: `fig_quality.pdf` (موفقیت بر حسب SNR، هر سناریو)، `fig_cost.pdf` (جفت‌ها و زمان)، `fig_convergence.pdf`، `fig_rho.pdf` (توزیع ρ و β*)، `fig_scaling.pdf`.
- `../article/tables/`: `tab_*.tex` و `numbers.tex`. **هر عددی که در متن مقاله هست یک ماکروی `\nm…` از `numbers.tex` است**، پس متن با نتایج هم‌خوان می‌مونه.
- هر رکورد در `quality_*.json`: `ok` (موفقیت)، `pairs`، `gap` (dB تا oracle)، `snr`، `ms`، `stopped`، `rho`، `second` (پاس دوم اجرا شد یا نه).

## پروتکل

- N = 1024، DCT-II، سیگنال حقیقی. SNR ورودی: ۴۰، ۳۵، …، ۵ dB.
- seedهای تست `200000…200039`، seedهای tune فقط برای انتخاب پارامترهای IMAT `210000…210007`، و `220000…220059` برای ρ. هیچ seed تستی برای انتخاب چیزی استفاده نمی‌شه.
- موفقیت (نویزی): الگوریتم با قاعده‌ی خودش توقف کنه و SNR خروجی حداکثر ۳ dB کمتر از least squares روی support واقعی باشه. بدون نویز: support دقیقاً درست باشه.
- IMAT برای هر سناریو و هر سطح نویز روی شبکه‌ی α × tol (۹×۳) tune می‌شه، پس سناریو و نویز رو «می‌دونه». NIHT/HTP/CGIHT-R با K و σ دقیق و توقف discrepancy با ضریب ۱٫۱ کار می‌کنن. RESCUE-C/1P/RESCUE هیچ اطلاعاتی جز `y`، `A` و `p` ندارن.
- هزینه = تعداد جفت‌ تبدیل‌ها (هر اعمال `A` یا `Aᵀ` نیم جفت). زمان با `perf_counter` دور فراخوانی الگوریتم، یک رشته، پایتون.

## راستی‌آزمایی: چی چک شد، چی نه

چک شده:
- **هم‌ارزی با کد قبلی**: `python tests/compare_with_legacy.py` خروجی کتابخانه‌ی تمیز رو با `papers/rescue/codes` روی ۹ سناریو × ۴ سطح نویز (۴۰، ۲۰، ۱۰ dB و بدون نویز) × ۳ seed مقایسه می‌کنه (IMAT، threshold-only، RESCUE-C/1P/RESCUE، HTP، CGIHT-R، NIHT، CGIHT). در اجرای من ۸۶۴ مقایسه، صفر اختلاف در ضرایب، `stopped` و تعداد جفت‌ها. این فقط یک بار روی همین مجموعه seed انجام شده.
- **تست‌ها**: ۱۷ تست (شمارش جفت‌ها، Lemma 1 (Richardson روی support ثابت)، ثابت κ، f و β*، بازیابی دقیق بدون نویز، ساختار پاس‌ها، و یک بررسی Monte Carlo که کران Proposition (leakage) با احتمال ≥ 1−δ برقراره).
- **تکرارپذیری**: اجرای دوباره‌ی `quality` برای S1 فیلدهای غیرزمانی (`ok`, `pairs`, `gap`, `snr`, `stopped`, `rho`, `second`) رو در ۲۸۸۰ رکورد عیناً تکرار کرد. زمان‌ها (`ms`) هر بار کمی فرق می‌کنن.
- همه‌ی جدول‌ها و عددهای مقاله از همین `results/` ساخته شدن.

چک نشده:
- **`main_rescue.tex` کامپایل نشده.** فقط بررسی ایستا انجام شد (محیط‌ها و آکولادها بالانس، همه‌ی `\cref` و `\cite` تعریف‌شده، همه‌ی فایل‌های `\input` و شکل‌ها وجود دارن، همه‌ی ماکروهای `\nm…` تعریف‌شدن). TikZ، جای شکل‌ها و جدول‌های عریض روی کامپایل واقعی ممکنه اصلاح بخواد.
- جمله‌های توصیفی متن («قابل‌مقایسه»، «حدود نصف») با چشم با جدول‌ها تطبیق داده شدن، نه خودکار.
- فقط DCT و سیگنال حقیقی. `dht / hadamard / rand` در `bases.py` هستن ولی فقط orthonormal بودنشون تست شده، نه عملکرد الگوریتم‌ها روی آن‌ها.
- زمان‌های wall-clock مخصوص یک ماشین‌ان و پایتونه؛ فقط نسبت‌ها و مقیاس‌پذیری معنی دارن.
- معنادار بودن آماری فقط با شمارش paired (بهتر/بدتر) گزارش شده، نه با آزمون رسمی.
