#!/usr/bin/env python3
"""
Wheel Strategy Scanner - Cash Secured Puts & Covered Calls
Scans for high-quality wheel strategy setups using live options data.

Usage:
  python wheel_scanner.py            # live mode (requires network to Yahoo Finance)
  python wheel_scanner.py --demo     # demo mode with realistic simulated data
"""

import sys
import subprocess

# ─── Dependency bootstrap ────────────────────────────────────────────────────
def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package, "-q"],
                          stderr=subprocess.DEVNULL)

for pkg, mod in [("yfinance", "yfinance"), ("pandas", "pandas"), ("numpy", "numpy")]:
    try:
        __import__(mod)
    except ImportError:
        print(f"Installing {pkg}...")
        install(pkg)

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, date
import warnings
import random
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
TICKERS = [
    "XLE", "XLF", "XOM", "CVX", "FCX", "NEM", "CLF",
    "JPM", "BAC", "GS", "CAT", "DE",
    "AAPL", "MSFT", "NVDA", "AMD", "PLTR", "COIN"
]

DTE_MIN = 14
DTE_MAX = 60
OTM_MIN = 0.05   # 5%
OTM_MAX = 0.20   # 20%
MIN_OI = 50
MAX_SPREAD_PCT = 0.20  # 20%


# ─────────────────────────────────────────────────────────────────────────────
# Scoring engine
# ─────────────────────────────────────────────────────────────────────────────
W_ANNUAL_RETURN = 25
W_IVR          = 25
W_OTM_SWEET    = 20
W_LIQUIDITY    = 15
W_DTE_SWEET    = 15


def score_setup(annual_return_pct, ivr, otm_pct, oi, spread_pct, dte):
    """Score a wheel setup 0-100 across five dimensions."""
    # 1. Annualized return (25pts) – 0%→0, 30%+→25
    ret_score = min(annual_return_pct / 30.0, 1.0) * W_ANNUAL_RETURN

    # 2. IV Rank (25pts) – higher IVR better for premium sellers
    ivr_score = (ivr / 100.0) * W_IVR

    # 3. OTM distance sweet spot 7-12% (20pts)
    otm_val = otm_pct * 100
    if 7 <= otm_val <= 12:
        otm_score = W_OTM_SWEET
    elif otm_val < 7:
        otm_score = (otm_val / 7.0) * W_OTM_SWEET
    else:
        otm_score = max(0, 1 - (otm_val - 12) / 8.0) * W_OTM_SWEET

    # 4. Liquidity: OI + spread (15pts)
    oi_score     = min(oi / 1000.0, 1.0)          * 0.6 * W_LIQUIDITY
    spread_score = max(0, 1 - spread_pct / 0.20)  * 0.4 * W_LIQUIDITY
    liq_score    = oi_score + spread_score

    # 5. DTE sweet spot 21-45 days (15pts)
    if 21 <= dte <= 45:
        dte_score = W_DTE_SWEET
    elif dte < 21:
        dte_score = (dte / 21.0) * W_DTE_SWEET
    else:
        dte_score = max(0, 1 - (dte - 45) / 15.0) * W_DTE_SWEET

    return round(ret_score + ivr_score + otm_score + liq_score + dte_score, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Live-data helpers
# ─────────────────────────────────────────────────────────────────────────────
def get_hist_vol(ticker_obj, window=30):
    try:
        hist = ticker_obj.history(period="1y", auto_adjust=True)
        if hist.empty or len(hist) < window + 5:
            return None
        closes = hist["Close"].dropna()
        log_returns = np.log(closes / closes.shift(1)).dropna()
        hv = log_returns.rolling(window).std().dropna() * np.sqrt(252)
        return hv if not hv.empty else None
    except Exception:
        return None


def estimate_ivr(current_iv, hv_series):
    if hv_series is None or len(hv_series) < 20:
        return 50
    hv_min, hv_max = hv_series.min(), hv_series.max()
    if hv_max <= hv_min:
        return 50
    return round(float(np.clip((current_iv - hv_min) / (hv_max - hv_min) * 100, 0, 100)), 1)


def mid_price(row):
    bid = row.get("bid", 0) or 0
    ask = row.get("ask", 0) or 0
    return (bid + ask) / 2.0 if bid > 0 and ask > 0 else (row.get("lastPrice", 0) or 0)


def spread_pct_calc(row):
    bid = row.get("bid", 0) or 0
    ask = row.get("ask", 0) or 0
    mid = (bid + ask) / 2.0
    return (ask - bid) / mid if mid > 0 else 1.0


def scan_ticker_live(ticker_sym):
    """Fetch real options chain from Yahoo Finance and return setups."""
    results = []
    try:
        tk    = yf.Ticker(ticker_sym)
        info  = tk.fast_info
        price = getattr(info, "last_price", None)
        if not price or price <= 0:
            hist = tk.history(period="2d", auto_adjust=True)
            if hist.empty:
                return results
            price = float(hist["Close"].iloc[-1])

        hv_series   = get_hist_vol(tk)
        expirations = tk.options
        if not expirations:
            return results

        today = datetime.now().date()

        for exp_str in expirations:
            exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
            dte = (exp_date - today).days
            if not (DTE_MIN <= dte <= DTE_MAX):
                continue

            try:
                chain = tk.option_chain(exp_str)
            except Exception:
                continue

            # — Cash Secured Puts ——————————————————————————————————————
            puts = chain.puts.copy()
            if not puts.empty:
                puts = puts[puts["strike"] < price]
                puts["otm_pct"] = (price - puts["strike"]) / price
                puts = puts[(puts["otm_pct"] >= OTM_MIN) & (puts["otm_pct"] <= OTM_MAX)]
                for _, row in puts.iterrows():
                    oi = int(row.get("openInterest", 0) or 0)
                    if oi < MIN_OI:
                        continue
                    sp = spread_pct_calc(row)
                    if sp >= MAX_SPREAD_PCT:
                        continue
                    premium = mid_price(row)
                    if premium <= 0:
                        continue
                    strike   = row["strike"]
                    otm_pct  = row["otm_pct"]
                    ann_ret  = (premium / strike) * (365 / dte) * 100
                    iv       = float(row.get("impliedVolatility", 0) or 0)
                    ivr      = estimate_ivr(iv, hv_series)
                    results.append({
                        "Ticker":   ticker_sym,
                        "Type":     "CSP",
                        "Price":    round(price, 2),
                        "Strike":   strike,
                        "OTM%":     round(otm_pct * 100, 1),
                        "Expiration": exp_str,
                        "DTE":      dte,
                        "Premium":  round(premium, 2),
                        "Ann.Ret%": round(ann_ret, 1),
                        "Est.IVR":  ivr,
                        "OI":       oi,
                        "Score":    score_setup(ann_ret, ivr, otm_pct, oi, sp, dte),
                    })

            # — Covered Calls ——————————————————————————————————————————
            calls = chain.calls.copy()
            if not calls.empty:
                calls = calls[calls["strike"] > price]
                calls["otm_pct"] = (calls["strike"] - price) / price
                calls = calls[(calls["otm_pct"] >= OTM_MIN) & (calls["otm_pct"] <= OTM_MAX)]
                for _, row in calls.iterrows():
                    oi = int(row.get("openInterest", 0) or 0)
                    if oi < MIN_OI:
                        continue
                    sp = spread_pct_calc(row)
                    if sp >= MAX_SPREAD_PCT:
                        continue
                    premium = mid_price(row)
                    if premium <= 0:
                        continue
                    strike   = row["strike"]
                    otm_pct  = row["otm_pct"]
                    ann_ret  = (premium / price) * (365 / dte) * 100
                    iv       = float(row.get("impliedVolatility", 0) or 0)
                    ivr      = estimate_ivr(iv, hv_series)
                    results.append({
                        "Ticker":   ticker_sym,
                        "Type":     "CC",
                        "Price":    round(price, 2),
                        "Strike":   strike,
                        "OTM%":     round(otm_pct * 100, 1),
                        "Expiration": exp_str,
                        "DTE":      dte,
                        "Premium":  round(premium, 2),
                        "Ann.Ret%": round(ann_ret, 1),
                        "Est.IVR":  ivr,
                        "OI":       oi,
                        "Score":    score_setup(ann_ret, ivr, otm_pct, oi, sp, dte),
                    })
    except Exception as e:
        print(f"  [!] {ticker_sym}: {e}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Demo mode – realistic simulated data (Feb 2026 representative prices)
# ─────────────────────────────────────────────────────────────────────────────
# Base prices reflect typical Feb 2026 market levels
DEMO_UNIVERSE = {
    # sym:  (price,  base_iv,  ivr,   sector_vol_adj)
    "XLE":  (90.42,  0.28,    62,    1.0),
    "XLF":  (47.85,  0.22,    55,    0.9),
    "XOM":  (108.30, 0.26,    58,    1.0),
    "CVX":  (161.50, 0.27,    60,    1.0),
    "FCX":  (44.70,  0.42,    74,    1.3),
    "NEM":  (43.20,  0.38,    68,    1.2),
    "CLF":  (14.85,  0.52,    80,    1.5),
    "JPM":  (242.10, 0.24,    52,    0.9),
    "BAC":  (47.30,  0.28,    57,    1.0),
    "GS":   (578.40, 0.26,    54,    0.9),
    "CAT":  (362.80, 0.29,    61,    1.0),
    "DE":   (428.60, 0.27,    59,    1.0),
    "AAPL": (228.50, 0.30,    63,    1.0),
    "MSFT": (408.20, 0.28,    60,    1.0),
    "NVDA": (138.75, 0.58,    82,    1.6),
    "AMD":  (118.30, 0.54,    78,    1.5),
    "PLTR": (72.40,  0.62,    85,    1.7),
    "COIN": (248.60, 0.75,    88,    2.0),
}

# Candidate expirations (weeks from today)
DEMO_EXPIRATIONS_WEEKS = [3, 4, 5, 6, 7, 8]


def demo_option_setups(ticker_sym):
    """Generate realistic options setups for demo mode."""
    if ticker_sym not in DEMO_UNIVERSE:
        return []
    price, base_iv, ivr, vol_adj = DEMO_UNIVERSE[ticker_sym]
    rng    = random.Random(hash(ticker_sym) + 42)   # deterministic per ticker
    today  = date.today()
    results = []

    for weeks in DEMO_EXPIRATIONS_WEEKS:
        # Standard options cycle: next Friday of the target week
        exp_date = today + timedelta(days=weeks * 7)
        # Snap to Friday
        exp_date += timedelta(days=(4 - exp_date.weekday()) % 7)
        dte = (exp_date - today).days
        if not (DTE_MIN <= dte <= DTE_MAX):
            continue
        exp_str = exp_date.strftime("%Y-%m-%d")

        # Generate 2-4 put strikes and 2-4 call strikes in the OTM range
        for opt_type in ("CSP", "CC"):
            n_strikes = rng.randint(2, 4)
            for _ in range(n_strikes):
                # OTM% uniformly in 5-20%, weighted toward sweet spot
                otm_val   = rng.triangular(0.05, 0.20, 0.09)
                otm_pct   = round(otm_val, 4)

                if opt_type == "CSP":
                    strike = round(price * (1 - otm_pct) / 0.5) * 0.5
                else:
                    strike = round(price * (1 + otm_pct) / 0.5) * 0.5

                # IV for this strike (smile: higher IV further OTM)
                iv = base_iv * vol_adj * (1 + otm_val * 0.5) * rng.uniform(0.90, 1.10)

                # Black-Scholes-like premium approximation
                t  = dte / 365.0
                premium_est = price * iv * np.sqrt(t) * 0.40 * (1 - otm_pct * 1.5)
                premium_est = max(0.05, premium_est)
                # Round to nearest $0.05
                premium = round(premium_est / 0.05) * 0.05

                # Liquidity varies by price/vol tier
                oi_base = int(500 * (price / 50) * vol_adj * rng.uniform(0.5, 3.0))
                oi      = max(MIN_OI + 10, oi_base)

                spread_factor = 0.04 + otm_val * 0.3          # wider spread further OTM
                spread_p      = min(spread_factor * rng.uniform(0.8, 1.2), 0.19)

                if opt_type == "CSP":
                    ann_ret = (premium / strike) * (365 / dte) * 100
                else:
                    ann_ret = (premium / price) * (365 / dte) * 100

                # Slightly perturb IVR per strike
                ivr_adj = round(min(100, max(0, ivr + rng.uniform(-8, 8))), 1)

                sc = score_setup(ann_ret, ivr_adj, otm_pct, oi, spread_p, dte)

                results.append({
                    "Ticker":     ticker_sym,
                    "Type":       opt_type,
                    "Price":      round(price, 2),
                    "Strike":     round(strike, 2),
                    "OTM%":       round(otm_pct * 100, 1),
                    "Expiration": exp_str,
                    "DTE":        dte,
                    "Premium":    round(premium, 2),
                    "Ann.Ret%":   round(ann_ret, 1),
                    "Est.IVR":    ivr_adj,
                    "OI":         oi,
                    "Score":      sc,
                })

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Display
# ─────────────────────────────────────────────────────────────────────────────
def print_results(df, mode_label):
    if df.empty:
        print("\n  No setups matched the filters.")
        return

    df = df.sort_values("Score", ascending=False).reset_index(drop=True)

    header = (
        f"{'#':>3}  {'Ticker':<6}  {'Type':<4}  {'Price':>8}  {'Strike':>8}  "
        f"{'OTM%':>5}  {'Expiration':<12}  {'DTE':>4}  {'Prem':>6}  "
        f"{'Ann%':>6}  {'IVR':>5}  {'OI':>7}  {'Score':>6}"
    )
    sep = "─" * len(header)

    print(f"\n  {len(df)} setups found ({mode_label}) — sorted by score:\n")
    print(header)
    print(sep)

    for i, row in df.iterrows():
        s = row["Score"]
        flag = "▲" if s >= 70 else ("●" if s >= 50 else "▽")
        print(
            f"{i+1:>3}  {row['Ticker']:<6}  {row['Type']:<4}  {row['Price']:>8.2f}  "
            f"{row['Strike']:>8.2f}  {row['OTM%']:>4.1f}%  {row['Expiration']:<12}  "
            f"{row['DTE']:>4}  {row['Premium']:>6.2f}  {row['Ann.Ret%']:>5.1f}%  "
            f"{row['Est.IVR']:>5.1f}  {row['OI']:>7,}  {s:>5.1f} {flag}"
        )

    print(sep)

    # Summary
    print(f"\n  SUMMARY")
    print(f"  Top score : {df['Score'].max():.1f}  ({df.iloc[0]['Ticker']} {df.iloc[0]['Type']} "
          f"${df.iloc[0]['Strike']:.2f} {df.iloc[0]['Expiration']})")
    print(f"  Avg score : {df['Score'].mean():.1f}")
    csps = df[df['Type'] == 'CSP']
    ccs  = df[df['Type'] == 'CC']
    print(f"  CSPs      : {len(csps)}  |  CCs: {len(ccs)}")
    print(f"  Avg Ann%  : {df['Ann.Ret%'].mean():.1f}%  |  Avg IVR: {df['Est.IVR'].mean():.1f}")

    # Top 5 per type
    print()
    for opt_type, label in [("CSP", "TOP 5 CSPs (Cash Secured Puts)"),
                             ("CC",  "TOP 5 CCs  (Covered Calls)")]:
        sub = df[df["Type"] == opt_type].head(5)
        if sub.empty:
            continue
        print(f"  {label}:")
        for _, r in sub.iterrows():
            print(
                f"    {r['Ticker']:<6}  Strike ${r['Strike']:>8.2f}  {r['Expiration']}  "
                f"OTM:{r['OTM%']:>4.1f}%  Prem:${r['Premium']:>6.2f}  "
                f"Ann:{r['Ann.Ret%']:>5.1f}%  IVR:{r['Est.IVR']:>5.1f}  Score:{r['Score']:>5.1f}"
            )
        print()

    # Scoring legend
    print("  SCORING LEGEND")
    print("  ▲ Score ≥ 70 (Strong)   ● 50-69 (Moderate)   ▽ < 50 (Weak)")
    print("  Weights: Ann.Ret% (25) | IVR (25) | OTM sweet 7-12% (20) "
          "| Liquidity (15) | DTE sweet 21-45d (15)")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    demo_mode = "--demo" in sys.argv

    print("=" * 75)
    print("  WHEEL STRATEGY SCANNER  —  Cash Secured Puts & Covered Calls")
    print(f"  Date      : {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  Tickers   : {', '.join(TICKERS)}")
    print(f"  Filters   : DTE {DTE_MIN}-{DTE_MAX}d | OTM {int(OTM_MIN*100)}-{int(OTM_MAX*100)}% "
          f"| OI > {MIN_OI} | Spread < {int(MAX_SPREAD_PCT*100)}%")
    if demo_mode:
        print("  Mode      : DEMO (simulated data — run without --demo for live data)")
    else:
        print("  Mode      : LIVE (fetching real options chains from Yahoo Finance)")
    print("=" * 75)

    all_results = []

    for sym in TICKERS:
        print(f"  Scanning {sym:<6}", end="", flush=True)

        if demo_mode:
            rows = demo_option_setups(sym)
        else:
            rows = scan_ticker_live(sym)

        # Apply filters (redundant in live path but ensures consistency)
        rows = [r for r in rows if r["OI"] >= MIN_OI]
        print(f"  → {len(rows):>3} setup(s)")
        all_results.extend(rows)

    df = pd.DataFrame(all_results) if all_results else pd.DataFrame()

    mode_label = "DEMO data" if demo_mode else "LIVE data"
    print_results(df, mode_label)

    if demo_mode:
        print()
        print("  NOTE: This is simulated data for illustration purposes.")
        print("  Run without --demo on a machine with Yahoo Finance access for live results.")
        print()


if __name__ == "__main__":
    main()
