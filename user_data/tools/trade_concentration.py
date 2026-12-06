#!/usr/bin/env python3
"""
trade_concentration.py - is a backtest's profit real, or carried by a few trades / one year / one pair?

  python user_data/tools/trade_concentration.py user_data/backtest_results                 # latest result in folder
  python user_data/tools/trade_concentration.py path/to/backtest-result-XXXX.zip --strategy TVConfluence \
         --extra-cost-pct 0.05

Reads Freqtrade's backtest export (.zip or .json) with only pandas/numpy. Prints:
  * headline stats (trades, win rate, profit factor, total profit)
  * dependence on the best trades (profit without the top 1 / 5 / 5% trades)
  * splits by year, side (long/short), pair and exit reason
  * profit after an extra round-trip cost haircut (fees/slippage you did not model)
  * bootstrap range of total profit and P(total <= 0), plus first-half vs second-half
and ends with plain-language FLAGS. Lesson behind it: a handful of trades in one rally can make a
mediocre trend system look great, and shorts often bleed in an up-market.
"""
import argparse
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def find_result(path: str) -> Path:
    p = Path(path)
    if not p.is_dir():
        return p
    last = p / ".last_result.json"
    if last.exists():
        name = json.loads(last.read_text())["latest_backtest"]
        if (p / name).exists():
            return p / name
    skip = ("_config.json", "_market_change.json", "_signals.pkl")
    cands = [c for c in p.glob("backtest-result-*") if c.suffix in (".zip", ".json") and not c.name.endswith(skip)]
    if not cands:
        sys.exit(f"no backtest-result-* files in {p}")
    return max(cands, key=lambda c: c.stat().st_mtime)


def load_trades(path: Path, strategy=None) -> pd.DataFrame:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist()
                     if n.endswith(".json") and not n.endswith(("_config.json", "_market_change.json"))]
            if not names:
                sys.exit("no result json inside the zip")
            data = json.loads(z.read(names[0]))
    else:
        data = json.loads(path.read_text())
    strategies = data["strategy"]
    if strategy is None:
        if len(strategies) > 1:
            sys.exit(f"several strategies in result {list(strategies)}; pass --strategy")
        strategy = next(iter(strategies))
    df = pd.DataFrame(strategies[strategy]["trades"])
    if df.empty:
        sys.exit("the result contains no trades")
    df["close_date"] = pd.to_datetime(df["close_date"], utc=True)
    df = df.sort_values("close_date").reset_index(drop=True)
    for col, default in (("leverage", 1.0), ("stake_amount", np.nan), ("is_short", False)):
        if col not in df:
            df[col] = default
    return df.assign(strategy=strategy)


def pf(x: pd.Series) -> float:
    gains, losses = x[x > 0].sum(), -x[x < 0].sum()
    return float("inf") if losses == 0 and gains > 0 else (gains / losses if losses > 0 else float("nan"))


def fmt(v, nd=2):
    return "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:,.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result", help="backtest_results folder, .zip or .json")
    ap.add_argument("--strategy", default=None)
    ap.add_argument("--extra-cost-pct", type=float, default=0.05,
                    help="extra ROUND-TRIP cost as %% of position notional (default 0.05)")
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()

    path = find_result(args.result)
    t = load_trades(path, args.strategy)
    pnl = t["profit_abs"].astype(float)
    flags = []

    print(f"result : {path.name}\nstrategy: {t['strategy'].iloc[0]}\n")
    n = len(t)
    print(f"trades {n} | win rate {100 * (pnl > 0).mean():.1f}% | profit factor {fmt(pf(pnl))} | "
          f"total profit {fmt(pnl.sum())} | avg {fmt(pnl.mean(), 3)} per trade")
    if n < 100:
        flags.append(f"only {n} trades - any conclusion is weak (aim for several hundred)")

    # dependence on best trades
    srt = pnl.sort_values(ascending=False).reset_index(drop=True)
    k5pct = max(1, math.ceil(0.05 * n))
    print("\n-- dependence on the best trades --")
    for label, k in (("top 1", 1), ("top 5", min(5, n)), (f"top 5% ({k5pct})", k5pct)):
        print(f"profit without {label:<12}: {fmt(pnl.sum() - srt.iloc[:k].sum())}")
    gross = pnl[pnl > 0].sum()
    share5 = srt.iloc[:min(5, n)].clip(lower=0).sum() / gross if gross > 0 else float("nan")
    print(f"share of gross profit from the 5 best trades: {100 * share5:.1f}%")
    if pnl.sum() > 0 and pnl.sum() - srt.iloc[:min(5, n)].sum() <= 0:
        flags.append("profit disappears when the 5 best trades are removed")
    if share5 > 0.5:
        flags.append(f"5 trades make {100 * share5:.0f}% of gross profit")

    # splits
    print("\n-- by year (close date) --")
    yr = t.groupby(t["close_date"].dt.year)["profit_abs"].agg(trades="count", profit="sum", pf=pf)
    print(yr.to_string(float_format=lambda v: f"{v:,.2f}"))
    if (yr["profit"] > 0).sum() <= max(1, len(yr) // 2) and len(yr) >= 2:
        flags.append("fewer than half of the calendar years are profitable")
    if pnl.sum() > 0 and yr["profit"].max() > 0.8 * pnl.sum() and len(yr) >= 2:
        flags.append("one year produces >80% of total profit")

    print("\n-- by side --")
    side = t.assign(side=np.where(t["is_short"], "short", "long")).groupby("side")["profit_abs"].agg(
        trades="count", profit="sum", pf=pf)
    print(side.to_string(float_format=lambda v: f"{v:,.2f}"))
    if "short" in side.index and "long" in side.index and side.loc["short", "profit"] < 0 < side.loc["long", "profit"]:
        flags.append("shorts lose while longs win - consider TVC_SIDE=long (and test it as its own hypothesis)")

    print("\n-- by pair (best 5 / worst 5) --")
    pp = t.groupby("pair")["profit_abs"].agg(trades="count", profit="sum", pf=pf).sort_values("profit")
    print(pd.concat([pp.tail(5)[::-1], pp.head(5)]).drop_duplicates().to_string(float_format=lambda v: f"{v:,.2f}"))
    print(f"profitable pairs: {(pp['profit'] > 0).sum()}/{len(pp)}")
    if len(pp) >= 5 and pnl.sum() > 0 and pp["profit"].max() > 0.5 * pnl.sum():
        flags.append("one pair makes >50% of total profit")

    if "exit_reason" in t:
        print("\n-- by exit reason --")
        print(t.groupby("exit_reason")["profit_abs"].agg(trades="count", profit="sum").to_string(
            float_format=lambda v: f"{v:,.2f}"))

    # cost haircut
    print(f"\n-- cost haircut (extra {args.extra_cost_pct}% round trip on notional) --")
    notional = t["stake_amount"].astype(float) * t["leverage"].astype(float)
    if notional.notna().all():
        for mult in (1, 2, 3):
            hair = pnl - notional * args.extra_cost_pct / 100.0 * mult
            print(f"x{mult} extra cost: total profit {fmt(hair.sum())}  (PF {fmt(pf(hair))})")
            if mult == 2 and pnl.sum() > 0 and hair.sum() <= 0:
                flags.append("profit is wiped out by 2x the extra cost assumption - fees/slippage sensitivity is high")
    else:
        print("stake_amount missing in the export; skipped")

    # halves + bootstrap
    h = n // 2
    print(f"\nfirst half profit {fmt(pnl.iloc[:h].sum())} | second half profit {fmt(pnl.iloc[h:].sum())}")
    if min(pnl.iloc[:h].sum(), pnl.iloc[h:].sum()) <= 0 < pnl.sum():
        flags.append("one half of the sample loses money")
    rng = np.random.default_rng(0)
    totals = rng.choice(pnl.to_numpy(), size=(args.boot, n), replace=True).sum(axis=1)
    lo, med, hi = np.percentile(totals, [5, 50, 95])
    p_loss = float((totals <= 0).mean())
    print(f"bootstrap total profit (iid trades): 5%={fmt(lo)}  median={fmt(med)}  95%={fmt(hi)}  P(total<=0)={p_loss:.3f}")
    if p_loss > 0.10:
        flags.append(f"bootstrap says P(total profit <= 0) = {p_loss:.0%}")

    # losing streak
    loss = (pnl < 0).astype(int).to_numpy()
    best = cur = 0
    for v in loss:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    print(f"longest losing streak: {best} trades")

    print("\n== FLAGS ==")
    print("\n".join(f" - {f}" for f in flags) if flags else " (none triggered - still not proof of an edge)")


if __name__ == "__main__":
    main()
