# TVConfluence — استراتژی فیوچرز Freqtrade از ترکیب اندیکاتورهای محبوب

> این یک **بستر تست** است، نه استراتژی با edge اثبات‌شده. هدف: ترکیب اندیکاتورهای پرطرفدار را **درست** تست کنید، نه اینکه خوش‌بینانه ببینید.
> مشاور مالی نیستم. اهرم می‌تواند به لیکوییدشدن برسد.

## ۱. فایل‌ها

| فایل | کجا بگذارید |
|---|---|
| `TVConfluence.py` | `user_data/strategies/` |
| `docker-compose.yml` | کنار پوشه‌ی `user_data` (پوشه‌ی پروژه) |
| `config_futures_dryrun.json` | `user_data/` |
| `tools/indicator_ic.py`، `tools/trade_concentration.py` | `user_data/tools/` (تا داخل Docker دیده شود) |

## ۲. منطق

۱۹ اندیکاتور رأی می‌دهند (+۱ / ۰ / −۱؛ ۱۸ اندیکاتور اصلی + VWAP که بعداً اضافه شد). اندیکاتورهای تقریباً مشابه در **خوشه** گذاشته شده‌اند تا پنج نوع ATR-trailing پنج رأی مستقل حساب نشوند.
`trend_score` = میانگین خوشه‌های روند، `mom_score` = میانگین خوشه‌های مومنتوم (هر دو بین −۱ و ۱).

| خوشه | اندیکاتورها (پارامتر استاندارد) |
|---|---|
| روند: ATR-trail | Supertrend (10, ×3) · UT Bot (1, 10) · AlphaTrend (14, ×1, MFI) · Range Filter (100, ×3) · Chandelier Exit (22, ×3) |
| روند: MA/ابر | EMA 50/200 · Ichimoku (9/26/52) · Donchian (20) |
| روند: جهت‌دار | ADX/DI (14, آستانه 20) · Vortex (14) · Aroon (25) |
| مومنتوم: نوسان‌گر | MACD (12/26/9) · Squeeze Momentum (فقط هیستوگرام) · WaveTrend (10/21) · RSI>50 · Stoch RSI |
| مومنتوم: حجم | CMF (20) · OBV در برابر EMA20 · VWAP (لنگر روزانه؛ ریست ۰۰:۰۰ UTC) |

**فیلترها:** Choppiness Index < 61.8 · روند ۴ساعته (Supertrend + EMA50) هم‌جهت · Williams VixFix (شورت را تا ۴ کندل پس از اسپایک وحشت ممنوع می‌کند).

- **ورود (فقط سیگنال تازه):** `trend_score ≥ 0.5` و `mom_score ≥ 0.3` و فیلترها. شورت قرینه است.
- **خروج:** `trend_score < 0`، یا حد ضرر ATR، یا تریل Chandelier‌مانند از نقطه‌ی اکسترمم (3×ATR).
- **ریسک:** اهرم ثابت ۲×، isolated؛ حجم طوری که برخورد حد ضرر اولیه ≈ ۰٫۵٪ سرمایه ضرر بدهد؛ Cooldown + StoplossGuard.
- همه‌ی پارامترها پیش‌فرض هستند و `optimize=False`. **تنظیم‌شان نکنید** مگر با برنامه (بخش ۵).

**عمداً کنار گذاشتم:** اندیکاتورهای مبتنی بر pivot/zigzag/swing (مثل Smart Money Concepts، S/R با pivot)، Nadaraya-Watson Envelope و هر چیزی با `lookahead` — یا repaint می‌کنند یا با تأخیر تأیید می‌شوند، پس بکتستشان گمراه‌کننده است. اسکریپت‌های بسته (protected) را هم نمی‌شود بازتولید کرد. همه‌ی اندیکاتورها از روی فرمول‌های عمومی **مستقل** پیاده‌سازی شده‌اند (کد کاربران کپی نشده؛ لایسنس هر اسکریپت اصلی با خودش است).

## ۲.۵ آماده‌سازی Docker (یک بار)

```bash
mkdir ft && cd ft                      # docker-compose.yml را همین‌جا بگذارید
docker compose pull
docker compose run --rm freqtrade create-userdir --userdir user_data
# بعد فایل‌ها را طبق جدول بخش ۱ در user_data کپی کنید
```
`docker compose up -d` ربات **dry-run** را راه می‌اندازد (در config مقدار `dry_run: true` است)؛ لاگ: `docker compose logs -f`؛ توقف: `docker compose down`.

## ۳. اجرا (Docker؛ بدون Docker فقط `docker compose run --rm freqtrade` را حذف کنید)

```bash
# ۱) دیتای فیوچرز (اگر Binance در کشور شما فیوچرز ندارد، exchange.name و مسیر دیتا را عوض کنید)
docker compose run --rm freqtrade download-data -c user_data/config_futures_dryrun.json \
    --timerange 20211201- -t 1h 4h --trading-mode futures

# ۲) غربالگری تک‌تک اندیکاتورها — فقط روی TRAIN
docker compose run --rm --entrypoint python freqtrade user_data/tools/indicator_ic.py \
    --data user_data/data/binance/futures --timeframe 1h \
    --start 2022-01-01 --end 2024-03-31 --horizons 4 24 --cost-bps 10

# ۳) بکتست TRAIN (با Protections)
docker compose run --rm freqtrade backtesting -c user_data/config_futures_dryrun.json \
    --strategy TVConfluence --timerange 20220101-20240331 --enable-protections --breakdown month

# ۴) آیا سود به چند معامله/یک سال/یک جفت تکیه دارد؟
docker compose run --rm --entrypoint python freqtrade user_data/tools/trade_concentration.py \
    user_data/backtest_results

# ۵) VALIDATION: همان بکتست با --timerange 20240401-20250630
# ۶) HOLDOUT: فقط یک بار، پس از قفل‌کردن همه‌چیز:  --timerange 20250701-
# ۷) Dry-run (همان کاری که docker compose up -d می‌کند)
docker compose up -d
```

بازه‌ها پیشنهادی‌اند. نکته‌ی مهم: بعد از ۶ دیگر چیزی را روی همان داده تغییر ندهید.

## ۴. سوئیچ‌های محیطی (بدون ویرایش فایل)

```bash
docker compose run --rm -e TVC_SIDE=long freqtrade backtesting ...          # فقط لانگ
docker compose run --rm -e TVC_ONLY=supertrend freqtrade backtesting ...    # خط پایه‌ی تک‌اندیکاتور
docker compose run --rm -e TVC_DISABLE=obv,cmf freqtrade backtesting ...    # حذف رأی‌دهنده
docker compose run --rm -e TVC_DISABLE=vwap freqtrade backtesting ...       # دقیقاً نسخه‌ی ۱۸تایی که اول بکتست شد
```
لانگ‌فقط و هر دو‌طرفه را **جدا** تست کنید؛ در بازار صعودی شورت‌ها معمولاً ضرر می‌دهند.

## ۵. پروتکل تست و معیار شکست (پیش از دیدن نتیجه بنویسید)

مثال از معیارها (عددها پیشنهادی‌اند، نه استاندارد):
1. TRAIN و VALIDATION هر دو: حداقل ۳۰۰ معامله در مجموع، Profit Factor ≥ 1.2 **بعد از کارمزد و funding**.
2. `trade_concentration.py` پرچم جدی نداشته باشد (سود بدون ۵ معامله‌ی برتر هنوز مثبت؛ یک سال/یک جفت بیش از ۵۰–۸۰٪ سود را نسازد؛ نیمه‌ی دوم/اول هر دو مثبت).
3. HOLDOUT (یک بار): PF ≥ 1.1، وگرنه توقف.
4. **اگر شرطی رد شد، متوقف شوید** و برای نجات استراتژی روی همان بازه دوباره تنظیم نکنید — همان مسیر overfit است.
5. هر بکتست = یک آزمایش. در فایل متنی ساده ثبتشان کنید (بازه، سوئیچ‌ها، پارامترها، نتیجه). تعداد آزمایش‌ها مهم است.
6. اگر `indicator_ic.py` روی TRAIN هیچ `CANDIDATE` نشان نداد، یعنی رأی‌دهنده‌ها اطلاعاتی برای ترکیب ندارند؛ فرضیه را عوض کنید، نه آستانه‌ها را.
7. Dry-run: حداقل ۴ تا ۸ هفته و ۳۰+ معامله؛ سپس سرمایه‌ی خیلی کم، اهرم ۱ تا ۲.

## ۶. چه چیزی تست شد و چه چیزی نشد

**تست‌شده (در sandbox، با stub به‌جای Freqtrade و داده‌ی مصنوعی):**
- RSI، ATR، MFI، Aroon، linreg، Supertrend در برابر پیاده‌سازی مرجع؛ ۳۶ تست پاس.
- **علّی بودن (بدون repaint):** حالت هر ۱۹ رأی‌دهنده و ۲ فیلتر روی `df[:k]` با حالت روی کل داده تا کندل k دقیقاً یکی است.
- **VWAP:** با پیاده‌سازی مرجع خط‌به‌خط (روزانه و هفتگی) مقایسه شد؛ با `TVC_DISABLE=vwap` سیگنال‌های ورود/خروج دقیقاً با نسخه‌ی ۱۸تایی قبلی یکی است (تست رگرسیون).
- همگرایی warm-up: با ۴۵۰ کندل شروع، حالت‌ها ≥ ۹۹٫۵٪ با تاریخچه‌ی کامل یکی‌اند (برای اجرای زنده مهم است).
- callbackهای `leverage` / `custom_stake_amount` / `custom_stoploss` در یک حلقه‌ی ساده اجرا شدند؛ سمت حد ضرر و سقف حجم درست بود.
- ابزارها: روی داده‌ی نویز خالص هیچ اندیکاتوری از FDR رد نشد؛ روی داده‌ی با persistence کاشته‌شده، اندیکاتورهای روند شناسایی شدند.

**تست‌نشده:**
- اجرای واقعی Freqtrade، داده‌ی واقعی صرافی، کارمزد/funding واقعی، رفتار fill در dry-run. ممکن است به‌خاطر تفاوت نسخه‌ی Freqtrade/pandas در اولین اجرا به اصلاح کوچکی نیاز باشد؛ خطا را بفرستید.
- هیچ عددی از داده‌ی مصنوعی «عملکرد» نیست.

## ۷. چرا این‌طور طراحی شد (خلاصه‌ی شواهد)

- یک بازبینی مستقل از پرطرفدارترین استراتژی Supertrend در TradingView (روی طلا و NZDUSD، نه کریپتو): نتیجه‌ی خوب طلا تقریباً کاملاً از رالی ۲۰۲۴–۲۰۲۶ بود، «بهترین» پارامتر به بازه‌ی تست بستگی داشت، چند معامله‌ی معدود نتیجه را می‌ساختند، شورت‌ها بیشتر می‌باختند و هرچه معاملات بیشتر، فاصله‌ی بین بکتست و حساب واقعی بیشتر. نتیجه‌ی نویسنده: فیلتر روند خوب، ربات مستقل ضعیف.
  همین‌ها دلیل تایم‌فریم ۱ ساعته (معامله‌ی کمتر)، پارامترهای ثابت، فیلتر ۴ساعته، جدا کردن لانگ/شورت و ابزار `trade_concentration.py` است.
- ترکیب اندیکاتورها اطلاعات تازه نمی‌آورد (همه تابع قیمت/حجم‌اند)؛ فقط فضای جست‌وجو را بزرگ می‌کند. به همین دلیل خوشه‌بندی، پارامتر ثابت و غربالگری با FDR.
