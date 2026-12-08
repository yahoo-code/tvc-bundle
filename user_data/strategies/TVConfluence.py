"""
TVConfluence - Freqtrade futures strategy (long/short, leveraged; backtest + dry-run ready).

IDEA
    A cluster-weighted vote of popular community-style indicators (TradingView favourites + classics).
    Every indicator is re-implemented here from its public formula in plain numpy/pandas, is CAUSAL
    (the value at bar t uses only bars <= t, so nothing repaints) and uses its usual default
    parameters (nothing is tuned).

    Near-duplicate indicators are grouped into clusters so that five ATR-trailing-stop variants do not
    count as five independent opinions:

        trend clusters    : atr_trail, ma_cloud, directional
        momentum clusters : oscillator, volume

        trend_score = mean of the trend-cluster means      -> [-1, +1]
        mom_score   = mean of the momentum-cluster means   -> [-1, +1]

    ENTRY (fresh signal only)
        long : trend_score >= trend_thr and mom_score >= mom_thr, market not choppy (Choppiness < 61.8),
               4h trend agrees (4h Supertrend up and close > 4h EMA50)
        short: mirror image, and blocked for 4 candles after a Williams-VixFix capitulation spike
    EXIT
        trend_score crosses exit_thr, ATR initial stop, or a Chandelier-style ATR trail from the extreme
    RISK
        low fixed leverage (default 2x, isolated margin), stake sized so that an ATR-stop hit loses
        about risk_pct % of equity, cooldown + stoploss-guard protections

ENV SWITCHES (handy for ablation / baselines, no file edits needed)
        TVC_ONLY=supertrend,macd     use only these voters
        TVC_DISABLE=obv,cmf          drop these voters
                                     (TVC_DISABLE=vwap reproduces the 18-voter version that was backtested first)
        TVC_SIDE=long|short|both     default both

HONEST NOTE
    Nothing here is a proven edge. It is a test-bed: screen the voters with user_data/tools/indicator_ic.py,
    backtest on train and validation windows, touch the hold-out once, then dry-run for weeks.

Requires futures mode: "trading_mode": "futures", "margin_mode": "isolated" (can_short = True).
"""
import logging
import os
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.exchange import timeframe_to_prev_date
from freqtrade.persistence import Trade
from freqtrade.strategy import DecimalParameter, IStrategy, informative, stoploss_from_absolute

logger = logging.getLogger(__name__)


# =========================================================================== #
#  Indicator library: numpy/pandas only, causal, standard parameters
#  Voters return a Series in {-1, 0, +1} (0 = neutral / warm-up).
# =========================================================================== #
def _rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder moving average (Pine ta.rma)."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def _tr(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1
    ).max(axis=1)


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    return _rma(_tr(df), n)


def _state(up, dn, index) -> pd.Series:
    """+1 / -1 / 0 from two boolean conditions."""
    return pd.Series(np.where(up, 1, np.where(dn, -1, 0)), index=index).astype("int8")


def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up, dn = d.clip(lower=0.0), (-d).clip(lower=0.0)
    ru, rd = _rma(up, n), _rma(dn, n)
    rsi = 100.0 - 100.0 / (1.0 + ru / rd.replace(0.0, np.nan))
    rsi = rsi.where(rd > 0, np.where(ru > 0, 100.0, 50.0))
    return rsi.where(ru.notna() & rd.notna())


def _mfi(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    rmf = tp * df["volume"]
    d = tp.diff()
    pos = rmf.where(d > 0, 0.0).rolling(n, min_periods=n).sum()
    neg = rmf.where(d < 0, 0.0).rolling(n, min_periods=n).sum()
    mfi = 100.0 - 100.0 / (1.0 + pos / neg.replace(0.0, np.nan))
    mfi = mfi.where(neg > 0, np.where(pos > 0, 100.0, 50.0))
    return mfi.where(pos.notna() & neg.notna())


def _linreg_end(s: pd.Series, n: int) -> pd.Series:
    """End-point of the rolling least-squares line (Pine linreg(src, n, 0))."""
    y = s.to_numpy(float)
    out = np.full(len(y), np.nan)
    if len(y) >= n:
        x = np.arange(n, dtype=float)
        xm = x.mean()
        w = (x - xm) / ((x - xm) ** 2).sum()
        win = np.lib.stride_tricks.sliding_window_view(y, n)
        out[n - 1:] = win.mean(axis=1) + (win @ w) * ((n - 1) - xm)
    return pd.Series(out, index=s.index)


def _dmi(df: pd.DataFrame, n: int = 14):
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = up.where((up > dn) & (up > 0), 0.0)
    minus_dm = dn.where((dn > up) & (dn > 0), 0.0)
    tr = _rma(_tr(df), n)
    plus = 100.0 * _rma(plus_dm, n) / tr
    minus = 100.0 * _rma(minus_dm, n) / tr
    tot = (plus + minus).replace(0.0, 1.0)
    adx = 100.0 * _rma((plus - minus).abs() / tot, n)
    return plus, minus, adx


# ----------------------------- trend voters -------------------------------- #
def st_supertrend(df: pd.DataFrame, n: int = 10, mult: float = 3.0) -> pd.Series:
    """Supertrend (ATR 10, x3)."""
    a = _atr(df, n).to_numpy()
    src = ((df["high"] + df["low"]) / 2.0).to_numpy()
    cl = df["close"].to_numpy()
    up, dn = src - mult * a, src + mult * a
    m = len(df)
    up_f, dn_f = np.full(m, np.nan), np.full(m, np.nan)
    out = np.zeros(m, dtype=np.int8)
    trend = 1
    for i in range(m):
        if np.isnan(a[i]):
            continue
        u, d = up[i], dn[i]
        if i > 0 and not np.isnan(up_f[i - 1]):
            u1, d1 = up_f[i - 1], dn_f[i - 1]
            if cl[i - 1] > u1:
                u = max(u, u1)
            if cl[i - 1] < d1:
                d = min(d, d1)
            if trend == -1 and cl[i] > d1:
                trend = 1
            elif trend == 1 and cl[i] < u1:
                trend = -1
        up_f[i], dn_f[i] = u, d
        out[i] = trend
    return pd.Series(out, index=df.index)


def st_utbot(df: pd.DataFrame, key: float = 1.0, n: int = 10) -> pd.Series:
    """UT Bot (ATR trailing stop, key 1, ATR 10)."""
    a = _atr(df, n).to_numpy()
    src = df["close"].to_numpy()
    m = len(df)
    ts = np.full(m, np.nan)
    out = np.zeros(m, dtype=np.int8)
    pos = 0
    for i in range(m):
        if np.isnan(a[i]):
            continue
        nloss = key * a[i]
        prev = ts[i - 1] if (i > 0 and not np.isnan(ts[i - 1])) else 0.0
        s = src[i]
        s1 = src[i - 1] if i > 0 else s
        if s > prev and s1 > prev:
            cur = max(prev, s - nloss)
        elif s < prev and s1 < prev:
            cur = min(prev, s + nloss)
        elif s > prev:
            cur = s - nloss
        else:
            cur = s + nloss
        ts[i] = cur
        if s1 < prev and s > prev:
            pos = 1
        elif s1 > prev and s < prev:
            pos = -1
        out[i] = pos
    return pd.Series(out, index=df.index)


def st_alphatrend(df: pd.DataFrame, coeff: float = 1.0, n: int = 14) -> pd.Series:
    """AlphaTrend (ATR 14 x1, MFI-gated); state = line above/below its 2-bar lag."""
    atr = _sma(_tr(df), n)
    up_t = (df["low"] - atr * coeff).to_numpy()
    dn_t = (df["high"] + atr * coeff).to_numpy()
    mfi = _mfi(df, n).to_numpy()
    at = np.full(len(df), np.nan)
    prev = np.nan
    for i in range(len(df)):
        if np.isnan(up_t[i]) or np.isnan(mfi[i]):
            continue
        if np.isnan(prev):
            cur = up_t[i] if mfi[i] >= 50 else dn_t[i]
        elif mfi[i] >= 50:
            cur = prev if up_t[i] < prev else up_t[i]
        else:
            cur = prev if dn_t[i] > prev else dn_t[i]
        at[i] = cur
        prev = cur
    s = pd.Series(at, index=df.index)
    lag = s.shift(2)
    raw = np.where(s > lag, 1.0, np.where(s < lag, -1.0, np.nan))
    return pd.Series(raw, index=df.index).ffill().fillna(0.0).astype("int8")


def st_rangefilter(df: pd.DataFrame, per: int = 100, mult: float = 3.0) -> pd.Series:
    """Range Filter (period 100, x3)."""
    x = df["close"].to_numpy()
    avrng = _ema(df["close"].diff().abs(), per)
    smrng = (_ema(avrng, per * 2 - 1) * mult).to_numpy()
    m = len(x)
    filt = np.full(m, np.nan)
    out = np.zeros(m, dtype=np.int8)
    upw = dnw = 0
    ini = 0
    for i in range(m):
        if np.isnan(smrng[i]):
            continue
        r = smrng[i]
        if i == 0 or np.isnan(filt[i - 1]):
            f = x[i]
        else:
            p = filt[i - 1]
            if x[i] > p:
                f = p if (x[i] - r) < p else (x[i] - r)
            else:
                f = p if (x[i] + r) > p else (x[i] + r)
            if f > p:
                upw, dnw = upw + 1, 0
            elif f < p:
                upw, dnw = 0, dnw + 1
        filt[i] = f
        if x[i] > f and upw > 0:
            ini = 1
        elif x[i] < f and dnw > 0:
            ini = -1
        out[i] = ini
    return pd.Series(out, index=df.index)


def st_chandelier(df: pd.DataFrame, n: int = 22, mult: float = 3.0) -> pd.Series:
    """Chandelier Exit direction (22, x3, close-based extremes)."""
    cl = df["close"]
    a = mult * _atr(df, n)
    ls0 = (cl.rolling(n, min_periods=n).max() - a).to_numpy()
    ss0 = (cl.rolling(n, min_periods=n).min() + a).to_numpy()
    c = cl.to_numpy()
    out = np.zeros(len(df), dtype=np.int8)
    d = 1
    ls_prev = ss_prev = np.nan
    for i in range(len(df)):
        if np.isnan(ls0[i]) or np.isnan(ss0[i]):
            continue
        ls, ss = ls0[i], ss0[i]
        if not np.isnan(ls_prev):
            if c[i - 1] > ls_prev:
                ls = max(ls, ls_prev)
            if c[i - 1] < ss_prev:
                ss = min(ss, ss_prev)
            if c[i] > ss_prev:
                d = 1
            elif c[i] < ls_prev:
                d = -1
        ls_prev, ss_prev = ls, ss
        out[i] = d
    return pd.Series(out, index=df.index)


def st_ema_regime(df: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.Series:
    f, s = _ema(df["close"], fast), _ema(df["close"], slow)
    return _state((df["close"] > s) & (f > s), (df["close"] < s) & (f < s), df.index)


def st_ichimoku(df: pd.DataFrame, conv_n: int = 9, base_n: int = 26, span_n: int = 52,
                disp: int = 26) -> pd.Series:
    """Ichimoku cloud: price vs the (already displaced, i.e. past-computed) cloud + Tenkan/Kijun."""
    hi, lo, cl = df["high"], df["low"], df["close"]

    def mid(n: int) -> pd.Series:
        return (hi.rolling(n, min_periods=n).max() + lo.rolling(n, min_periods=n).min()) / 2.0

    conv, base = mid(conv_n), mid(base_n)
    span_a = ((conv + base) / 2.0).shift(disp - 1)
    span_b = mid(span_n).shift(disp - 1)
    both = pd.concat([span_a, span_b], axis=1)
    top, bot = both.max(axis=1, skipna=False), both.min(axis=1, skipna=False)
    return _state((cl > top) & (conv > base), (cl < bot) & (conv < base), df.index)


def st_donchian(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Donchian breakout state (20); persists until the opposite breakout."""
    hi = df["high"].rolling(n, min_periods=n).max().shift(1)
    lo = df["low"].rolling(n, min_periods=n).min().shift(1)
    ev = pd.Series(
        np.where(df["close"] > hi, 1.0, np.where(df["close"] < lo, -1.0, np.nan)), index=df.index
    )
    return ev.ffill().fillna(0.0).astype("int8")


def st_adx(df: pd.DataFrame, n: int = 14, thr: float = 20.0) -> pd.Series:
    plus, minus, adx = _dmi(df, n)
    return _state((adx > thr) & (plus > minus), (adx > thr) & (minus > plus), df.index)


def st_vortex(df: pd.DataFrame, n: int = 14) -> pd.Series:
    vm_p = (df["high"] - df["low"].shift(1)).abs()
    vm_m = (df["low"] - df["high"].shift(1)).abs()
    s_tr = _tr(df).rolling(n, min_periods=n).sum()
    vi_p = vm_p.rolling(n, min_periods=n).sum() / s_tr
    vi_m = vm_m.rolling(n, min_periods=n).sum() / s_tr
    return _state(vi_p > vi_m, vi_p < vi_m, df.index)


def st_aroon(df: pd.DataFrame, n: int = 25) -> pd.Series:
    w = n + 1
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    up, dn = np.full(len(df), np.nan), np.full(len(df), np.nan)
    if len(df) >= w:
        wh = np.lib.stride_tricks.sliding_window_view(h, w)[:, ::-1]  # col 0 = current bar
        wl = np.lib.stride_tricks.sliding_window_view(l, w)[:, ::-1]
        up[w - 1:] = 100.0 * (n - np.argmax(wh, axis=1)) / n
        dn[w - 1:] = 100.0 * (n - np.argmin(wl, axis=1)) / n
    up, dn = pd.Series(up, index=df.index), pd.Series(dn, index=df.index)
    return _state(up > dn, up < dn, df.index)


_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def st_vwap(df: pd.DataFrame, anchor: str = "D") -> pd.Series:
    """Anchored VWAP: +1 = close above it, -1 = below. Default anchor "D" resets every UTC day (what
    TradingView's session VWAP does on a 24/7 market); "W" resets every Monday 00:00 UTC.
    Causal: only cumulative sums from the anchor bar up to the current bar. Without a 'date' column
    (unit tests) it falls back to a rolling 24-bar VWAP."""
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = tp * df["volume"]
    if "date" in df.columns:
        days = (pd.to_datetime(df["date"], utc=True) - _EPOCH) // pd.Timedelta(days=1)
        key = days if anchor == "D" else (days + 3) // 7
        vwap = pv.groupby(key).cumsum() / df["volume"].groupby(key).cumsum().replace(0.0, np.nan)
    else:
        vwap = (pv.rolling(24, min_periods=24).sum()
                / df["volume"].rolling(24, min_periods=24).sum().replace(0.0, np.nan))
    return _state(df["close"] > vwap, df["close"] < vwap, df.index)


# ---------------------------- momentum voters ------------------------------ #
def mo_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, sig: int = 9) -> pd.Series:
    macd = _ema(df["close"], fast) - _ema(df["close"], slow)
    hist = macd - _ema(macd, sig)
    return _state(hist > 0, hist < 0, df.index)


def mo_squeeze(df: pd.DataFrame, length: int = 20) -> pd.Series:
    """Squeeze Momentum histogram (LazyBear style): rising above 0 / falling below 0.
    (The BB-inside-KC squeeze flag itself is not used as a vote.)"""
    hh = df["high"].rolling(length, min_periods=length).max()
    ll = df["low"].rolling(length, min_periods=length).min()
    mid = ((hh + ll) / 2.0 + _sma(df["close"], length)) / 2.0
    val = _linreg_end(df["close"] - mid, length)
    d = val.diff()
    return _state((val > 0) & (d > 0), (val < 0) & (d < 0), df.index)


def mo_wavetrend(df: pd.DataFrame, n1: int = 10, n2: int = 21) -> pd.Series:
    ap = (df["high"] + df["low"] + df["close"]) / 3.0
    esa = _ema(ap, n1)
    d = _ema((ap - esa).abs(), n1)
    ci = (ap - esa) / (0.015 * d.replace(0.0, np.nan))
    wt1 = _ema(ci, n2)
    wt2 = _sma(wt1, 4)
    return _state(wt1 > wt2, wt1 < wt2, df.index)


def mo_rsi(df: pd.DataFrame, n: int = 14) -> pd.Series:
    r = _rsi(df["close"], n)
    return _state(r > 50, r < 50, df.index)


def mo_stochrsi(df: pd.DataFrame, rsi_n: int = 14, st_n: int = 14, k: int = 3, d: int = 3) -> pd.Series:
    r = _rsi(df["close"], rsi_n)
    lo, hi = r.rolling(st_n, min_periods=st_n).min(), r.rolling(st_n, min_periods=st_n).max()
    st = 100.0 * (r - lo) / (hi - lo).replace(0.0, np.nan)
    kk = _sma(st, k)
    dd = _sma(kk, d)
    return _state(kk > dd, kk < dd, df.index)


def mo_cmf(df: pd.DataFrame, n: int = 20) -> pd.Series:
    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    mfv = ((2.0 * df["close"] - df["low"] - df["high"]) / rng).fillna(0.0) * df["volume"]
    vol = df["volume"].rolling(n, min_periods=n).sum().replace(0.0, np.nan)
    cmf = mfv.rolling(n, min_periods=n).sum() / vol
    return _state(cmf > 0, cmf < 0, df.index)


def mo_obv(df: pd.DataFrame, n: int = 20) -> pd.Series:
    obv = (np.sign(df["close"].diff().fillna(0.0)) * df["volume"]).cumsum()
    ma = _ema(obv, n)
    return _state(obv > ma, obv < ma, df.index)


# -------------------------------- filters ---------------------------------- #
def chop_index(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Choppiness Index (14). > 61.8 = choppy, < 38.2 = trending."""
    s = _tr(df).rolling(n, min_periods=n).sum()
    rng = df["high"].rolling(n, min_periods=n).max() - df["low"].rolling(n, min_periods=n).min()
    return 100.0 * np.log10(s / rng.replace(0.0, np.nan)) / np.log10(n)


def vixfix_spike(df: pd.DataFrame, pd_: int = 22, bbl: int = 20, mult: float = 2.0,
                 lb: int = 50, ph: float = 0.85) -> pd.Series:
    """Williams VixFix capitulation spike (ChrisMoody defaults)."""
    hc = df["close"].rolling(pd_, min_periods=pd_).max()
    wvf = (hc - df["low"]) / hc * 100.0
    upper = _sma(wvf, bbl) + mult * wvf.rolling(bbl, min_periods=bbl).std(ddof=0)
    range_high = wvf.rolling(lb, min_periods=lb).max() * ph
    return ((wvf >= upper) | (wvf >= range_high)).astype("int8")


STATE_FUNCS = {
    "supertrend": st_supertrend, "utbot": st_utbot, "alphatrend": st_alphatrend,
    "rangefilter": st_rangefilter, "chandelier": st_chandelier,
    "ema_regime": st_ema_regime, "ichimoku": st_ichimoku, "donchian": st_donchian,
    "adx_di": st_adx, "vortex": st_vortex, "aroon": st_aroon,
    "macd": mo_macd, "squeeze": mo_squeeze, "wavetrend": mo_wavetrend,
    "rsi50": mo_rsi, "stochrsi": mo_stochrsi,
    "cmf": mo_cmf, "obv": mo_obv, "vwap": st_vwap,
}
CLUSTERS = {
    "atr_trail": ["supertrend", "utbot", "alphatrend", "rangefilter", "chandelier"],
    "ma_cloud": ["ema_regime", "ichimoku", "donchian"],
    "directional": ["adx_di", "vortex", "aroon"],
    "oscillator": ["macd", "squeeze", "wavetrend", "rsi50", "stochrsi"],
    "volume": ["cmf", "obv", "vwap"],
}
TREND_CLUSTERS = ("atr_trail", "ma_cloud", "directional")
MOM_CLUSTERS = ("oscillator", "volume")


def compute_states(df: pd.DataFrame) -> dict:
    """All voter states for an OHLCV dataframe (columns open/high/low/close/volume)."""
    return {name: fn(df) for name, fn in STATE_FUNCS.items()}


def enabled_indicators() -> set:
    names = {m for members in CLUSTERS.values() for m in members}
    only = {x.strip() for x in os.environ.get("TVC_ONLY", "").split(",") if x.strip()}
    off = {x.strip() for x in os.environ.get("TVC_DISABLE", "").split(",") if x.strip()}
    unknown = (only | off) - names
    if unknown:
        raise ValueError(f"TVC_ONLY/TVC_DISABLE: unknown voter(s) {sorted(unknown)}; valid: {sorted(names)}")
    return (only or names) - off


def cluster_score(states: dict, index, enabled: set, clusters) -> pd.Series:
    """Mean over clusters of (mean over enabled voters in the cluster)."""
    parts = []
    for cname in clusters:
        members = [states[m].astype(float) for m in CLUSTERS[cname] if m in enabled]
        if members:
            parts.append(pd.concat(members, axis=1).mean(axis=1))
    if not parts:
        return pd.Series(0.0, index=index)
    return pd.concat(parts, axis=1).mean(axis=1)


# =========================================================================== #
#  Strategy
# =========================================================================== #
class TVConfluence(IStrategy):
    INTERFACE_VERSION = 3
    can_short = True
    timeframe = "1h"
    startup_candle_count = 450          # Range Filter needs ~300, EMA200 ~200
    process_only_new_candles = True

    minimal_roi = {"0": 100}            # ROI disabled: exits come from signal / ATR stops
    stoploss = -0.30                    # hard floor (leveraged ratio); real stop is custom_stoploss
    use_custom_stoploss = True
    trailing_stop = False
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    # Parameters: defaults only (optimize=False). Tuning them is how overfitting starts.
    trend_thr = DecimalParameter(0.2, 0.9, default=0.5, decimals=2, space="buy", optimize=False)
    mom_thr = DecimalParameter(0.0, 0.8, default=0.3, decimals=2, space="buy", optimize=False)
    exit_thr = DecimalParameter(-0.5, 0.5, default=0.0, decimals=2, space="sell", optimize=False)
    atr_stop_mult = DecimalParameter(1.5, 5.0, default=3.0, decimals=1, space="sell", optimize=False)
    atr_trail_mult = DecimalParameter(1.5, 6.0, default=3.0, decimals=1, space="sell", optimize=False)
    leverage_x = DecimalParameter(1.0, 5.0, default=2.0, decimals=1, space="buy", optimize=False)
    risk_pct = DecimalParameter(0.1, 2.0, default=0.5, decimals=2, space="buy", optimize=False)

    chop_max = 61.8
    side_mode = os.environ.get("TVC_SIDE", "both").strip().lower()   # long | short | both

    @property
    def protections(self):
        return [
            {"method": "CooldownPeriod", "stop_duration_candles": 2},
            {
                "method": "StoplossGuard",
                "lookback_period_candles": 48,
                "trade_limit": 3,
                "stop_duration_candles": 12,
                "only_per_pair": False,
            },
        ]

    # ----------------------------- indicators ------------------------------ #
    @informative("4h")
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["st_dir"] = st_supertrend(dataframe, 10, 3.0)
        dataframe["ema50"] = _ema(dataframe["close"], 50)
        return dataframe

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        states = compute_states(dataframe)
        enabled = enabled_indicators()
        cols = {f"s_{k}": v for k, v in states.items()}
        cols["trend_score"] = cluster_score(states, dataframe.index, enabled, TREND_CLUSTERS)
        cols["mom_score"] = cluster_score(states, dataframe.index, enabled, MOM_CLUSTERS)
        cols["atr"] = _atr(dataframe, 14)
        cols["chop"] = chop_index(dataframe)
        spike = vixfix_spike(dataframe)
        cols["wvf_recent"] = spike.rolling(4, min_periods=1).max().astype("int8")
        return pd.concat([dataframe, pd.DataFrame(cols, index=dataframe.index)], axis=1)

    # ------------------------------- signals ------------------------------- #
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = dataframe
        trending = df["chop"] < self.chop_max
        liquid = df["volume"] > 0
        htf_up = (df["st_dir_4h"] == 1) & (df["close_4h"] > df["ema50_4h"])
        htf_dn = (df["st_dir_4h"] == -1) & (df["close_4h"] < df["ema50_4h"])

        long_ok = (
            (df["trend_score"] >= self.trend_thr.value)
            & (df["mom_score"] >= self.mom_thr.value)
            & trending & htf_up & liquid
        )
        short_ok = (
            (df["trend_score"] <= -self.trend_thr.value)
            & (df["mom_score"] <= -self.mom_thr.value)
            & trending & htf_dn & liquid & (df["wvf_recent"] == 0)
        )
        long_new = long_ok & ~long_ok.shift(1, fill_value=False)
        short_new = short_ok & ~short_ok.shift(1, fill_value=False)

        df["enter_long"] = 0
        df["enter_short"] = 0
        if self.side_mode in ("both", "long"):
            df.loc[long_new, ["enter_long", "enter_tag"]] = (1, "tvc_long")
        if self.side_mode in ("both", "short"):
            df.loc[short_new, ["enter_short", "enter_tag"]] = (1, "tvc_short")
        return df

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = dataframe
        liquid = df["volume"] > 0
        df["exit_long"] = 0
        df["exit_short"] = 0
        df.loc[(df["trend_score"] < self.exit_thr.value) & liquid, ["exit_long", "exit_tag"]] = (
            1, "trend_lost")
        df.loc[(df["trend_score"] > -self.exit_thr.value) & liquid, ["exit_short", "exit_tag"]] = (
            1, "trend_lost")
        return df

    # ------------------------------- risk ---------------------------------- #
    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float, entry_tag: Optional[str],
                 side: str, **kwargs) -> float:
        return float(min(self.leverage_x.value, max_leverage))

    def custom_stake_amount(self, pair: str, current_time: datetime, current_rate: float,
                            proposed_stake: float, min_stake: Optional[float], max_stake: float,
                            leverage: float, entry_tag: Optional[str], side: str,
                            **kwargs) -> float:
        """Size so that hitting the initial ATR stop loses ~risk_pct % of equity; never above one slot."""
        try:
            df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            atr = float(df["atr"].iloc[-1])
            if not np.isfinite(atr) or atr <= 0 or current_rate <= 0:
                return proposed_stake
            stop_dist = self.atr_stop_mult.value * atr / current_rate        # fraction of price
            equity = float(self.wallets.get_total_stake_amount())
            stake = equity * self.risk_pct.value / 100.0 / (stop_dist * max(leverage, 1.0))
            return float(min(stake, proposed_stake, max_stake))
        except Exception as exc:  # noqa: BLE001 - never block an entry because of sizing
            logger.warning("custom_stake_amount fallback for %s: %s", pair, exc)
            return proposed_stake

    def custom_stoploss(self, pair: str, trade: Trade, current_time: datetime, current_rate: float,
                        current_profit: float, after_fill: bool, **kwargs) -> Optional[float]:
        """Initial stop = entry -/+ k*ATR(signal candle); then a Chandelier trail from the extreme."""
        df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if df is None or df.empty or "atr" not in df:
            return None
        entry_candle = timeframe_to_prev_date(self.timeframe, trade.open_date_utc)
        before = df.loc[df["date"] < entry_candle]
        since = df.loc[df["date"] >= entry_candle]
        atr_now = float(df["atr"].iloc[-1])
        atr_entry = float(before["atr"].iloc[-1]) if not before.empty else atr_now
        if not (np.isfinite(atr_now) and np.isfinite(atr_entry)) or atr_now <= 0 or atr_entry <= 0:
            return None

        if trade.is_short:
            extreme = min(float(since["low"].min()), trade.open_rate) if not since.empty else trade.open_rate
            init_stop = trade.open_rate + self.atr_stop_mult.value * atr_entry
            trail = extreme + self.atr_trail_mult.value * atr_now
            stop = min(init_stop, trail)
        else:
            extreme = max(float(since["high"].max()), trade.open_rate) if not since.empty else trade.open_rate
            init_stop = trade.open_rate - self.atr_stop_mult.value * atr_entry
            trail = extreme - self.atr_trail_mult.value * atr_now
            stop = max(init_stop, trail)
        return stoploss_from_absolute(
            stop, current_rate, is_short=trade.is_short, leverage=trade.leverage
        )
