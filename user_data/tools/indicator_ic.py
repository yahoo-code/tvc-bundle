#!/usr/bin/env python3
"""
indicator_ic.py - screen every TVConfluence voter on REAL candles before trusting any combination.

Question asked per voter (and per ensemble): when it says +1 / -1, does the next H-bar return move the
same way, on average, by more than chance - and by more than costs?   (signal * forward log-return)

Guards against fooling yourself
  * non-overlapping samples: one observation per H bars on a global time grid
  * returns are AVERAGED ACROSS PAIRS at each timestamp before the t-test (pairs are highly correlated;
    pooling them would fake significance)
  * Benjamini-Hochberg FDR over all voters x horizons (with ~40 tests a couple "pass" by luck at p<0.05)
  * year-by-year stability and a cost hurdle (--cost-bps = round trip, re-entered every H bars)

Usage (inside the Freqtrade environment, after `download-data`):
  python user_data/tools/indicator_ic.py --data user_data/data/binance/futures --timeframe 1h \
      --start 2022-01-01 --end 2024-03-31 --horizons 4 24 --cost-bps 10
Docker:
  docker compose run --rm --entrypoint python freqtrade user_data/tools/indicator_ic.py --data user_data/data/binance/futures ...

Run it on the TRAIN window only. Never on your hold-out.
"""
import argparse
import glob
import gzip
import json
import math
import os
import sys

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with Freqtrade candle files (searched recursively)")
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--glob", default=None, help="override file pattern, default *-<tf>-futures.*")
    ap.add_argument("--strategy-dir", default="user_data/strategies")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--horizons", type=int, nargs="+", default=[4, 24], help="forward horizons in bars")
    ap.add_argument("--cost-bps", type=float, default=10.0, help="round-trip cost hurdle in bps")
    ap.add_argument("--min-pairs", type=int, default=3, help="min pairs with a signal at a timestamp")
    ap.add_argument("--trend-thr", type=float, default=0.5)
    ap.add_argument("--mom-thr", type=float, default=0.3)
    ap.add_argument("--pairs", nargs="*", default=None, help="optional filter, e.g. BTC_USDT_USDT")
    ap.add_argument("--out", default=None, help="optional CSV with the full table")
    return ap.parse_args()


def tf_minutes(tf: str) -> int:
    return int(tf[:-1]) * {"m": 1, "h": 60, "d": 1440, "w": 10080}[tf[-1]]


def load_candles(path: str) -> pd.DataFrame:
    low = path.lower()
    if low.endswith(".feather"):
        df = pd.read_feather(path)
    elif low.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif low.endswith(".csv"):
        df = pd.read_csv(path)
    elif low.endswith(".json") or low.endswith(".json.gz"):
        opener = gzip.open if low.endswith(".gz") else open
        with opener(path, "rt") as fh:
            raw = json.load(fh)
        df = pd.DataFrame(raw, columns=["date", "open", "high", "low", "close", "volume"])
        df["date"] = pd.to_datetime(df["date"], unit="ms", utc=True)
    else:
        raise ValueError(f"unsupported candle file: {path}")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df[["date", "open", "high", "low", "close", "volume"]].sort_values("date").reset_index(drop=True)


def find_files(args):
    pats = [args.glob] if args.glob else [f"*-{args.timeframe}-futures.*", f"*-{args.timeframe}.*"]
    files = []
    for pat in pats:
        files = sorted(glob.glob(os.path.join(args.data, "**", pat), recursive=True))
        if files:
            break
    if args.pairs:
        files = [f for f in files if any(os.path.basename(f).startswith(p + "-") for p in args.pairs)]
    return files


def bh_fdr(p: np.ndarray) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def main():
    args = parse_args()
    sys.path.insert(0, os.path.abspath(args.strategy_dir))
    try:
        import TVConfluence as tv
    except ModuleNotFoundError as exc:
        sys.exit(f"Cannot import TVConfluence ({exc}).\nRun inside the Freqtrade environment, e.g.\n"
                 "  docker compose run --rm --entrypoint python freqtrade user_data/tools/indicator_ic.py --data ...")

    files = find_files(args)
    if not files:
        sys.exit(f"no candle files found under {args.data} (timeframe {args.timeframe})")
    bar_min = tf_minutes(args.timeframe)
    start = pd.Timestamp(args.start, tz="UTC") if args.start else None
    end = pd.Timestamp(args.end, tz="UTC") + pd.Timedelta(days=1) if args.end else None
    print(f"{len(files)} files, timeframe {args.timeframe}, horizons {args.horizons} bars, "
          f"window {args.start or 'begin'} .. {args.end or 'end'}")

    enabled = set(tv.STATE_FUNCS)
    collected = {}          # (name, H) -> list[Series]
    for f in files:
        pair = os.path.basename(f).split(f"-{args.timeframe}")[0]
        df = load_candles(f)
        if len(df) < 1200:
            print(f"  skip {pair}: only {len(df)} candles")
            continue
        states = tv.compute_states(df)
        ts_ = tv.cluster_score(states, df.index, enabled, tv.TREND_CLUSTERS)
        ms_ = tv.cluster_score(states, df.index, enabled, tv.MOM_CLUSTERS)
        signals = dict(states)
        signals["ENSEMBLE"] = pd.Series(
            np.where((ts_ >= args.trend_thr) & (ms_ >= args.mom_thr), 1,
                     np.where((ts_ <= -args.trend_thr) & (ms_ <= -args.mom_thr), -1, 0)), index=df.index)
        signals["ENS_trend_only"] = pd.Series(
            np.where(ts_ >= args.trend_thr, 1, np.where(ts_ <= -args.trend_thr, -1, 0)), index=df.index)
        minutes = (df["date"] - EPOCH) // pd.Timedelta(minutes=1)
        window = pd.Series(True, index=df.index)
        if start is not None:
            window &= df["date"] >= start
        if end is not None:
            window &= df["date"] < end
        close = df["close"]
        for H in args.horizons:
            fwd = np.log(close.shift(-H) / close)
            grid = (minutes % (H * bar_min) == 0) & window & fwd.notna()
            for name, sig in signals.items():
                s = sig.astype(float).where(sig != 0)
                sr = (s * fwd)[grid]
                sr.index = df.loc[grid, "date"]
                collected.setdefault((name, H), []).append(sr.rename(pair))
        print(f"  {pair}: {len(df)} candles")

    rows = []
    for (name, H), series in collected.items():
        wide = pd.concat(series, axis=1)
        wide = wide[wide.notna().sum(axis=1) >= args.min_pairs]
        m = wide.mean(axis=1)
        if len(m) < 30:
            continue
        mean, sd = float(m.mean()), float(m.std(ddof=1))
        t = mean / (sd / math.sqrt(len(m))) if sd > 0 else 0.0
        p = math.erfc(abs(t) / math.sqrt(2.0))
        yearly = m.groupby(m.index.year).mean()
        rows.append({
            "voter": name, "H": H, "n_obs": len(m), "avg_pairs": float(wide.notna().sum(axis=1).mean()),
            "edge_bps": mean * 1e4, "t": t, "p": p,
            "years_pos": float((yearly > 0).mean()), "n_years": len(yearly),
        })
    if not rows:
        sys.exit("not enough data to evaluate anything (need >= 30 grid timestamps with >= min-pairs signals)")
    res = pd.DataFrame(rows)
    res["q_fdr"] = bh_fdr(res["p"].to_numpy())
    res["net_bps"] = res["edge_bps"] - args.cost_bps

    def verdict(r):
        if r["q_fdr"] < 0.10 and r["net_bps"] > 0 and r["years_pos"] >= 0.6:
            return "CANDIDATE"
        if r["q_fdr"] < 0.10 and r["edge_bps"] > 0:
            return "edge < cost" if r["net_bps"] <= 0 else "unstable"
        return "-"

    res["verdict"] = res.apply(verdict, axis=1)
    res = res.sort_values(["q_fdr", "t"], ascending=[True, False]).reset_index(drop=True)
    pd.set_option("display.width", 200)
    print("\nedge_bps = mean(signal * forward return) per H-bar trade, gross, averaged across pairs per timestamp")
    print(res.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    n_tests = len(res)
    print(f"\n{n_tests} tests. Expected 'lucky' hits at unadjusted p<0.05 even with zero real edge: "
          f"~{0.05 * n_tests:.1f}. Only trust rows with q_fdr<0.10, net_bps>0 AND stable across years.")
    print("Significance is still optimistic (cross-sectional dependence, regime clustering, costs/funding "
          "ignored). A CANDIDATE is a reason to backtest further, not a reason to trade.")
    if args.out:
        res.to_csv(args.out, index=False)
        print("saved", args.out)


if __name__ == "__main__":
    main()
