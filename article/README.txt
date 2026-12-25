راهنمای استفاده از تمپلیت IEEEtran فارسی (XeLaTeX + xepersian + BibTeX)
======================================================================

محتویات:
  - main.tex        : فایل اصلی مقاله
  - references.bib  : فایل منابع (BibTeX)

پیش‌نیازها:
  1) یک توزیع کامل LaTeX (TeX Live یا MiKTeX) که کلاس IEEEtran و
     استایل IEEEtran.bst را همراه داشته باشد. اکثر توزیع‌های کامل
     (full) این‌ها را از قبل دارند. در غیر این صورت از CTAN بگیرید:
     https://ctan.org/pkg/ieeetran
     و هر دو فایل IEEEtran.cls و IEEEtran.bst را کنار main.tex بگذارید.

  2) بسته‌ی xepersian و یک فونت فارسی نصب‌شده روی سیستم.

  3) روی Overleaf:
     - پروژه‌ی جدید بسازید، main.tex و references.bib را آپلود کنید.
     - از منوی Menu، Compiler را روی XeLaTeX بگذارید.
     - کلاس IEEEtran و استایل IEEEtran.bst در Overleaf از قبل موجودند.
     - Overleaf معمولاً bibtex را خودکار اجرا می‌کند؛ اگر ارجاع‌ها
       به‌صورت [?] نمایش داده شد، روی Recompile کلیک کنید یا از
       منوی Logs گزینه‌ی "Recompile from scratch" را بزنید.

نحوه‌ی کامپایل (روی سیستم شخصی، به‌ترتیب و دقیقاً همین چهار دستور):
  xelatex main.tex
  bibtex main
  xelatex main.tex
  xelatex main.tex

  (bibtex فایل references.bib را می‌خواند و فایل main.bbl را می‌سازد؛
   دو اجرای بعدی xelatex برای درج درست منابع و شماره‌گذاری لازم است.)

اضافه‌کردن منبع جدید:
  در references.bib یک ورودی جدید مثل @article یا @inproceedings یا
  @book اضافه کنید و یک key دلخواه (مثل ref4) به آن بدهید. سپس در
  main.tex در جای مناسب بنویسید: \cite{ref4}

سوئیچ بین حالت یک‌ستونی و دوستونی:
  در ابتدای main.tex خط زیر را می‌بینید:

      \documentclass[journal]{IEEEtran}

  برای یک‌ستونی کردن مقاله، آن را به این شکل تغییر دهید:

      \documentclass[journal,onecolumn]{IEEEtran}

  یعنی فقط با اضافه یا حذف کردن کلمه‌ی «onecolumn» در همان خط،
  بین حالت یک‌ستونی و دوستونی جابه‌جا می‌شوید و باقی فرمت بدون
  تغییر می‌ماند.

نکات:
  - برای درج شکل، از بخش کامنت‌شده‌ی \includegraphics در main.tex
    استفاده کنید و نام فایل تصویر را جایگزین کنید.
  - سبک ارجاع‌دهی روی استاندارد IEEE (bibliographystyle{IEEEtran})
    تنظیم شده است.
