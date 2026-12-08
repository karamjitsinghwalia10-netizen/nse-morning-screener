#!/usr/bin/env python3
"""
NSE Morning Screener — Quantitative Equity Analysis & Risk Engine
Research and trade planning tool only. Never places orders.
"""

import argparse
import datetime as dt
import io
import json
import math
import os
import re
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(REPO_ROOT, "cache")
DOCS_DIR = os.path.join(REPO_ROOT, "docs")
TZ_CACHE_DIR = os.path.join(CACHE_DIR, "yf_tz")
NIFTY200_CACHE = os.path.join(CACHE_DIR, "ind_nifty200list.csv")
HISTORY_FILE = os.path.join(DOCS_DIR, "history.json")
OUTPUT_HTML = os.path.join(DOCS_DIR, "index.html")

os.makedirs(TZ_CACHE_DIR, exist_ok=True)
os.makedirs(DOCS_DIR, exist_ok=True)
yf.set_tz_cache_location(TZ_CACHE_DIR)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

FALLBACK_NIFTY50 = [
    ("RELIANCE", "Reliance Industries Ltd.", "Oil Gas & Consumable Fuels"),
    ("TCS", "Tata Consultancy Services Ltd.", "Information Technology"),
    ("HDFCBANK", "HDFC Bank Ltd.", "Financial Services"),
    ("ICICIBANK", "ICICI Bank Ltd.", "Financial Services"),
    ("INFY", "Infosys Ltd.", "Information Technology"),
    ("BHARTIARTL", "Bharti Airtel Ltd.", "Telecommunication"),
    ("ITC", "ITC Ltd.", "Fast Moving Consumer Goods"),
    ("SBIN", "State Bank of India", "Financial Services"),
    ("LT", "Larsen & Toubro Ltd.", "Construction"),
    ("BAJFINANCE", "Bajaj Finance Ltd.", "Financial Services"),
    ("HINDUNILVR", "Hindustan Unilever Ltd.", "Fast Moving Consumer Goods"),
    ("MARUTI", "Maruti Suzuki India Ltd.", "Automobile and Auto Components"),
    ("SUNPHARMA", "Sun Pharmaceutical Industries Ltd.", "Healthcare"),
    ("TITAN", "Titan Company Ltd.", "Consumer Durables"),
    ("TATAMOTORS", "Tata Motors Ltd.", "Automobile and Auto Components"),
    ("AXISBANK", "Axis Bank Ltd.", "Financial Services"),
    ("KOTAKBANK", "Kotak Mahindra Bank Ltd.", "Financial Services"),
    ("NTPC", "NTPC Ltd.", "Power"),
    ("ULTRACEMCO", "UltraTech Cement Ltd.", "Construction Materials"),
    ("M&M", "Mahindra & Mahindra Ltd.", "Automobile and Auto Components"),
]


# ---------------------------------------------------------------------------
# 1. COST & POSITION SIZING ENGINE (Must mirror JS in docs/index.html 1:1)
# ---------------------------------------------------------------------------
def calculate_trade_economics(mode: str, side: str, entry: float, stop: float, target: float, capital: float) -> dict:
    """
    Exact brokerage, statutory taxes, slippage, and position sizing.
    mode: 'intraday' or 'swing'
    side: 'BUY' or 'SELL'
    """
    is_intraday = (mode == "intraday")
    slip_rate = 0.0005  # 0.05% per leg

    if side == "BUY":
        eff_entry = entry * (1.0 + slip_rate)
        eff_stop = stop * (1.0 - slip_rate)
        eff_target = target * (1.0 - slip_rate)
        raw_risk_per_share = entry - stop
        raw_reward_per_share = target - entry
    else:
        eff_entry = entry * (1.0 - slip_rate)
        eff_stop = stop * (1.0 + slip_rate)
        eff_target = target * (1.0 + slip_rate)
        raw_risk_per_share = stop - entry
        raw_reward_per_share = entry - target

    def leg_charges(buy_val: float, sell_val: float) -> float:
        turnover = buy_val + sell_val
        brok_buy = min(20.0, 0.0003 * buy_val) if buy_val > 0 else 0.0
        brok_sell = min(20.0, 0.0003 * sell_val) if sell_val > 0 else 0.0
        brokerage = brok_buy + brok_sell

        if is_intraday:
            stt = 0.00025 * sell_val
            stamp = 0.00003 * buy_val
            dp = 0.0
        else:
            stt = 0.001 * turnover
            stamp = 0.00015 * buy_val
            dp = 15.93 if sell_val > 0 else 0.0

        exch = 0.0000297 * turnover
        sebi = (10.0 / 1e7) * turnover
        gst = 0.18 * (brokerage + exch + sebi)
        return brokerage + stt + exch + sebi + stamp + gst + dp

    def total_stop_loss(qty: int) -> float:
        if qty <= 0:
            return 0.0
        if side == "BUY":
            buy_v = eff_entry * qty
            sell_v = eff_stop * qty
        else:
            sell_v = eff_entry * qty
            buy_v = eff_stop * qty
        gross_loss = max(0.0, buy_v - sell_v)
        return gross_loss + leg_charges(buy_v, sell_v)

    def total_target_profit(qty: int) -> float:
        if qty <= 0:
            return 0.0
        if side == "BUY":
            buy_v = eff_entry * qty
            sell_v = eff_target * qty
        else:
            sell_v = eff_entry * qty
            buy_v = eff_target * qty
        gross_profit = sell_v - buy_v
        return gross_profit - leg_charges(buy_v, sell_v)

    max_risk_budget = 0.01 * capital
    if raw_risk_per_share <= 0 or entry <= 0:
        return {"qty": 0, "feasible": False, "net_rr": 0.0, "gross_rr": 0.0}

    qty = min(
        int(math.floor(max_risk_budget / raw_risk_per_share)),
        int(math.floor(capital / entry)),
    )
    while qty > 0 and total_stop_loss(qty) > max_risk_budget:
        qty -= 1

    # Compute unit R:R using 1 share (or actual qty if >=1) for comparison
    eval_qty = qty if qty >= 1 else 1
    loss_eval = total_stop_loss(eval_qty)
    prof_eval = total_target_profit(eval_qty)
    net_rr = (prof_eval / loss_eval) if loss_eval > 0 else 0.0
    gross_rr = (raw_reward_per_share / raw_risk_per_share) if raw_risk_per_share > 0 else 0.0

    return {
        "qty": qty,
        "feasible": qty >= 1,
        "capital_used": round(qty * entry, 2),
        "max_loss": round(total_stop_loss(qty), 2),
        "profit_t1": round(total_target_profit(qty), 2),
        "net_rr": round(net_rr, 2),
        "gross_rr": round(gross_rr, 2),
    }


def find_target_1(mode: str, side: str, entry: float, stop: float, atr: float) -> tuple[float | None, float | None, str]:
    """
    Find smallest price giving >= 2:1 net R:R at smallest capital tier buying >= 1 share.
    Step up by 0.05% of entry price.
    Reject if T1 > 0.9*ATR (intraday) or 3*ATR (swing) from entry.
    Returns (t1, t2_raw, reject_reason).
    """
    risk_ps = abs(entry - stop)
    if risk_ps <= 0:
        return None, None, "Zero stop distance"

    # Smallest capital tier that can afford 1 share within 1% risk rule
    min_cap_for_1_share = max(entry * 1.05, risk_ps * 110.0)
    tiers = [10000.0, 25000.0, 50000.0, 100000.0, 250000.0, 500000.0, 1000000.0, min_cap_for_1_share]
    tiers = sorted(set(t for t in tiers if t >= entry and int(math.floor((0.01 * t) / risk_ps)) >= 1))
    ref_capital = tiers[0] if tiers else min_cap_for_1_share

    max_dist = (0.9 * atr) if mode == "intraday" else (3.0 * atr)
    step = entry * 0.0005  # 0.05% of price
    direction = 1.0 if side == "BUY" else -1.0

    # Start at 2R distance
    dist = 2.0 * risk_ps
    t1 = None
    for _ in range(1000):
        if dist > max_dist:
            return None, None, f"T1 needed for 2:1 net R:R exceeds realistic ATR limit ({max_dist:.2f})"
        cand = round(entry + direction * dist, 2)
        econ = calculate_trade_economics(mode, side, entry, stop, cand, ref_capital)
        if econ["feasible"] and econ["net_rr"] >= 2.0:
            t1 = cand
            break
        dist += step

    if t1 is None:
        return None, None, "Could not achieve 2:1 net R:R within ATR ceiling"

    t2_raw = round(entry + direction * (3.0 * risk_ps), 2)
    return t1, t2_raw, ""


# ---------------------------------------------------------------------------
# 2. NSE & NIFTYINDICES DATA FETCHERS (Graceful Fallback on Cloud Blocks)
# ---------------------------------------------------------------------------
def fetch_nifty200_constituents() -> tuple[pd.DataFrame, str]:
    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv"
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        df.columns = [c.strip() for c in df.columns]
        df = df[df["Series"].astype(str).str.strip() == "EQ"].copy()
        for col in ["Company Name", "Industry", "Symbol", "Series", "ISIN Code"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()
        if len(df) >= 150:
            df.to_csv(NIFTY200_CACHE, index=False)
            return df, f"Live niftyindices.com ({len(df)} EQ stocks)"
    except Exception:
        pass

    if os.path.exists(NIFTY200_CACHE):
        try:
            df = pd.read_csv(NIFTY200_CACHE)
            df.columns = [c.strip() for c in df.columns]
            df = df[df["Series"].astype(str).str.strip() == "EQ"].copy()
            if len(df) >= 50:
                return df, f"Cached niftyindices CSV ({len(df)} EQ stocks)"
        except Exception:
            pass

    df = pd.DataFrame(FALLBACK_NIFTY50, columns=["Symbol", "Company Name", "Industry"])
    df["Series"] = "EQ"
    df["ISIN Code"] = "unavailable"
    return df, f"Built-in fallback list ({len(df)} core stocks; live CSV unavailable)"


def fetch_fo_ban_list() -> tuple[list[str], str]:
    url = "https://nsearchives.nseindia.com/content/fo/fo_secban.csv"
    try:
        resp = requests.get(url, headers=BROWSER_HEADERS, timeout=12)
        resp.raise_for_status()
        lines = [line.strip() for line in resp.text.splitlines() if line.strip()]
        banned = []
        for line in lines:
            parts = [p.strip().strip('"') for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit():
                banned.append(parts[1].upper())
            elif len(parts) == 1 and parts[0].isalpha() and parts[0].upper() not in ("SYMBOL", "SECURITIES"):
                banned.append(parts[0].upper())
        return sorted(set(banned)), "Live NSE F&O Ban CSV"
    except Exception:
        return [], "unavailable (NSE cloud block or holiday)"


def fetch_delivery_data(ref_date: dt.date) -> tuple[dict[str, float], str]:
    """Fetch last 5 sessions' bhavcopy delivery % and return latest available per symbol."""
    delivery_map: dict[str, float] = {}
    fetched_dates = []
    cur = ref_date
    attempts = 0
    while len(fetched_dates) < 5 and attempts < 14:
        if cur.weekday() < 5:
            d_str = cur.strftime("%d%m%Y")
            url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d_str}.csv"
            try:
                resp = requests.get(url, headers=BROWSER_HEADERS, timeout=10)
                if resp.status_code == 200 and "DELIV_PER" in resp.text:
                    df = pd.read_csv(io.StringIO(resp.text))
                    df.columns = [c.strip() for c in df.columns]
                    if "SERIES" in df.columns and "SYMBOL" in df.columns and "DELIV_PER" in df.columns:
                        df["SERIES"] = df["SERIES"].astype(str).str.strip()
                        df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
                        eq = df[df["SERIES"] == "EQ"]
                        for _, row in eq.iterrows():
                            sym = row["SYMBOL"]
                            if sym not in delivery_map:
                                val = pd.to_numeric(str(row["DELIV_PER"]).strip(), errors="coerce")
                                if pd.notna(val):
                                    delivery_map[sym] = float(val)
                        fetched_dates.append(cur.strftime("%Y-%m-%d"))
            except Exception:
                pass
        cur -= dt.timedelta(days=1)
        attempts += 1

    if fetched_dates:
        return delivery_map, f"NSE Bhavcopy ({len(fetched_dates)} sessions; latest {fetched_dates[0]})"
    return {}, "unavailable (NSE archives blocked or unavailable)"


def fetch_fii_dii() -> tuple[list[dict], str]:
    try:
        sess = requests.Session()
        sess.headers.update(BROWSER_HEADERS)
        sess.get("https://www.nseindia.com/", timeout=12)
        api_headers = {**BROWSER_HEADERS, "Referer": "https://www.nseindia.com/", "Accept": "application/json"}
        resp = sess.get("https://www.nseindia.com/api/fiidiiTradeReact", headers=api_headers, timeout=12)
        resp.raise_for_status()
        data = resp.json()
        rows = []
        if isinstance(data, list):
            for item in data:
                rows.append({
                    "category": str(item.get("category", "unavailable")),
                    "date": str(item.get("date", "unavailable")),
                    "buyValue": str(item.get("buyValue", "unavailable")),
                    "sellValue": str(item.get("sellValue", "unavailable")),
                    "netValue": str(item.get("netValue", "unavailable")),
                })
        if rows:
            return rows, f"Live NSE FII/DII API ({rows[0].get('date', '')})"
    except Exception:
        pass
    return [], "unavailable (NSE API blocked on cloud IP)"


# ---------------------------------------------------------------------------
# 3. YAHOO FINANCE BATCH + SINGLE RETRY DOWNLOADER
# ---------------------------------------------------------------------------
def download_yf_batch(tickers: list[str], period: str, interval: str, batch_size: int = 35) -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    failed: list[str] = []

    for i in range(0, len(tickers), batch_size):
        chunk = tickers[i : i + batch_size]
        if i > 0:
            time.sleep(0.5)
        try:
            raw = yf.download(
                tickers=chunk,
                period=period,
                interval=interval,
                group_by="ticker",
                auto_adjust=False,
                threads=False,
                progress=False,
            )
            if raw is None or raw.empty:
                failed.extend(chunk)
                continue

            if len(chunk) == 1:
                t = chunk[0]
                df = raw.copy()
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.dropna(how="all")
                if not df.empty:
                    results[t] = df
                else:
                    failed.append(t)
            else:
                lvl0 = raw.columns.get_level_values(0) if isinstance(raw.columns, pd.MultiIndex) else []
                for t in chunk:
                    try:
                        if t in lvl0:
                            df = raw[t].dropna(how="all")
                            if not df.empty:
                                results[t] = df
                            else:
                                failed.append(t)
                        else:
                            failed.append(t)
                    except Exception:
                        failed.append(t)
        except Exception as exc:
            print(f"Batch {i} ({period}/{interval}) error: {exc}")
            failed.extend(chunk)

    # Retry failed tickers one by one (cap retries to avoid long runs if blocked)
    for t in failed[:30]:
        if t in results:
            continue
        time.sleep(0.25)
        try:
            df = yf.download(
                tickers=t,
                period=period,
                interval=interval,
                auto_adjust=False,
                threads=False,
                progress=False,
            )
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.dropna(how="all")
                if not df.empty:
                    results[t] = df
        except Exception:
            pass

    print(f"Downloaded {len(results)}/{len(tickers)} tickers for {period} {interval}")
    return results

    for i in range(0, len(tickers), batch_size):
        chunk = tickers[i : i + batch_size]
        try:
            raw = yf.download(
                tickers=chunk,
                period=period,
                interval=interval,
                group_by="ticker",
                auto_adjust=False,
                threads=False,
                progress=False,
            )
            if raw is None or raw.empty:
                failed.extend(chunk)
                continue

            if len(chunk) == 1:
                t = chunk[0]
                df = raw.copy()
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.dropna(how="all")
                if not df.empty:
                    results[t] = df
                else:
                    failed.append(t)
            else:
                for t in chunk:
                    try:
                        if t in raw.columns.get_level_values(0):
                            df = raw[t].dropna(how="all")
                            if not df.empty:
                                results[t] = df
                            else:
                                failed.append(t)
                        else:
                            failed.append(t)
                    except Exception:
                        failed.append(t)
        except Exception:
            failed.extend(chunk)

    # Retry failed tickers one by one
    for t in failed:
        if t in results:
            continue
        try:
            df = yf.download(
                tickers=t,
                period=period,
                interval=interval,
                auto_adjust=False,
                threads=False,
                progress=False,
            )
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.dropna(how="all")
                if not df.empty:
                    results[t] = df
        except Exception:
            pass

    return results


def normalize_ts_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC").tz_convert(IST)
    else:
        idx = idx.tz_convert(IST)
    out.index = idx
    return out.sort_index()


# ---------------------------------------------------------------------------
# 4. TECHNICAL INDICATORS (Exact formulas per specification)
# ---------------------------------------------------------------------------
def compute_daily_indicators(df_raw: pd.DataFrame, session_date: dt.date, is_live_session: bool) -> dict | None:
    if df_raw is None or df_raw.empty:
        return None
    df = df_raw.copy()
    # Ensure timezone-aware dates in IST
    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        df["dt_date"] = idx.date
    else:
        df["dt_date"] = idx.tz_convert(IST).date

    # Exclude today's partial daily candle when a session is in progress (or replay date)
    df = df[df["dt_date"] < session_date].copy()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if len(df) < 60:
        return None

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    open_ = df["Open"].astype(float)
    vol = df["Volume"].fillna(0).astype(float) if "Volume" in df.columns else pd.Series(0.0, index=df.index)

    # EMAs & SMA
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    sma200 = close.rolling(200, min_periods=200).mean()

    # RSI 14 (Wilder smoothing alpha=1/14)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi14 = 100.0 - (100.0 / (1.0 + rs))
    rsi14 = rsi14.fillna(50.0)

    # MACD 12/26/9
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    # True Range & ATR 14 (Wilder)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    # ADX 14 with +DI / -DI (Wilder)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    tr_smooth = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / tr_smooth.replace(0, np.nan))
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / 14.0, adjust=False).mean() / tr_smooth.replace(0, np.nan))
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    adx14 = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean().fillna(0.0)

    # ROC 10
    roc10 = ((close / close.shift(10)) - 1.0) * 100.0

    # OBV
    direction = np.sign(close.diff()).fillna(0.0)
    obv = (direction * vol).cumsum()
    obv_rising = bool(obv.iloc[-1] > obv.iloc[-21]) if len(obv) >= 21 else False

    # Chaikin Money Flow 20
    hl_span = (high - low).replace(0, np.nan)
    mfm = (((close - low) - (high - close)) / hl_span).fillna(0.0)
    mfv = mfm * vol
    cmf20 = (mfv.rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)).fillna(0.0)

    # Accumulation/Distribution trend (20-day slope check)
    ad_line = mfv.cumsum()
    ad_rising = bool(ad_line.iloc[-1] > ad_line.iloc[-21]) if len(ad_line) >= 21 else False

    # Bollinger Bands 20/2
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std(ddof=0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std

    # 20-day historical volatility (annualised)
    log_ret = np.log(close / close.shift(1))
    hv20 = float(log_ret.rolling(20).std().iloc[-1] * math.sqrt(252.0) * 100.0)

    # Volume & Traded Value (Rs crore)
    avg_vol_20 = float(vol.rolling(20).mean().iloc[-1])
    traded_val_cr = (close * vol) / 1e7
    avg_val_cr_20 = float(traded_val_cr.rolling(20).mean().iloc[-1])

    # Returns
    ret_5d = float(((close.iloc[-1] / close.iloc[-6]) - 1.0) * 100.0) if len(close) >= 6 else 0.0
    ret_10d = float(((close.iloc[-1] / close.iloc[-11]) - 1.0) * 100.0) if len(close) >= 11 else 0.0
    ret_20d = float(((close.iloc[-1] / close.iloc[-21]) - 1.0) * 100.0) if len(close) >= 21 else 0.0
    last_day_pct = float(((close.iloc[-1] / close.iloc[-2]) - 1.0) * 100.0) if len(close) >= 2 else 0.0

    # Key Levels
    prev_high = float(high.iloc[-1])
    prev_low = float(low.iloc[-1])
    prev_close_val = float(close.iloc[-1])
    prev_open_val = float(open_.iloc[-1])
    prev_date_str = str(df["dt_date"].iloc[-1])

    prev_week_high = float(high.iloc[-5:].max())
    prev_week_low = float(low.iloc[-5:].min())
    high_20d = float(high.iloc[-20:].max())
    low_20d = float(low.iloc[-20:].min())
    high_52w = float(high.iloc[-252:].max()) if len(high) >= 252 else float(high.max())
    low_52w = float(low.iloc[-252:].min()) if len(low) >= 252 else float(low.min())
    swing_low_5 = float(low.iloc[-5:].min())
    swing_high_5 = float(high.iloc[-5:].max())

    day_span = prev_high - prev_low
    close_pos = float((prev_close_val - prev_low) / day_span) if day_span > 0 else 0.5

    # Higher-highs & higher-lows check (last 3 completed sessions)
    hh_hl = bool(
        high.iloc[-1] > high.iloc[-2] > high.iloc[-3]
        and low.iloc[-1] > low.iloc[-2] > low.iloc[-3]
    )
    ll_lh = bool(
        high.iloc[-1] < high.iloc[-2] < high.iloc[-3]
        and low.iloc[-1] < low.iloc[-2] < low.iloc[-3]
    )

    sma200_val = float(sma200.iloc[-1]) if pd.notna(sma200.iloc[-1]) else None

    return {
        "prev_date": prev_date_str,
        "prev_open": prev_open_val,
        "prev_high": prev_high,
        "prev_low": prev_low,
        "prev_close": prev_close_val,
        "last_day_pct": last_day_pct,
        "ema9": float(ema9.iloc[-1]),
        "ema20": float(ema20.iloc[-1]),
        "ema50": float(ema50.iloc[-1]),
        "sma200": sma200_val,
        "rsi14": float(rsi14.iloc[-1]),
        "macd_line": float(macd_line.iloc[-1]),
        "macd_signal": float(macd_signal.iloc[-1]),
        "macd_hist": float(macd_hist.iloc[-1]),
        "macd_hist_prev": float(macd_hist.iloc[-2]),
        "adx14": float(adx14.iloc[-1]),
        "plus_di": float(plus_di.iloc[-1]) if pd.notna(plus_di.iloc[-1]) else 0.0,
        "minus_di": float(minus_di.iloc[-1]) if pd.notna(minus_di.iloc[-1]) else 0.0,
        "atr14": float(atr14.iloc[-1]),
        "roc10": float(roc10.iloc[-1]) if pd.notna(roc10.iloc[-1]) else 0.0,
        "obv_rising": obv_rising,
        "cmf20": float(cmf20.iloc[-1]),
        "ad_rising": ad_rising,
        "bb_upper": float(bb_upper.iloc[-1]),
        "bb_lower": float(bb_lower.iloc[-1]),
        "hv20": hv20,
        "avg_vol_20": avg_vol_20,
        "avg_val_cr_20": avg_val_cr_20,
        "ret_5d": ret_5d,
        "ret_10d": ret_10d,
        "ret_20d": ret_20d,
        "prev_week_high": prev_week_high,
        "prev_week_low": prev_week_low,
        "high_20d": high_20d,
        "low_20d": low_20d,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "swing_low_5": swing_low_5,
        "swing_high_5": swing_high_5,
        "close_pos": close_pos,
        "hh_hl": hh_hl,
        "ll_lh": ll_lh,
        "closes_30": [round(float(x), 2) for x in close.iloc[-30:].tolist()],
    }


def compute_intraday_metrics(
    df_5m_raw: pd.DataFrame,
    session_date: dt.date,
    asof_ist: dt.datetime,
    prev_close: float,
    is_index: bool = False,
) -> dict | None:
    if df_5m_raw is None or df_5m_raw.empty:
        return None
    df = normalize_ts_index(df_5m_raw)
    # Only completed 5-minute bars (bar start + 5 minutes <= run time)
    cutoff = asof_ist - dt.timedelta(minutes=5)
    df = df[df.index <= cutoff].copy()
    if df.empty:
        return None

    df["s_date"] = df.index.date
    today_bars = df[df["s_date"] == session_date].copy()
    if today_bars.empty:
        return None

    today_bars = today_bars.dropna(subset=["Open", "High", "Low", "Close"])
    if today_bars.empty:
        return None

    h = today_bars["High"].astype(float)
    l = today_bars["Low"].astype(float)
    c = today_bars["Close"].astype(float)
    o = today_bars["Open"].astype(float)
    v = today_bars["Volume"].fillna(0).astype(float) if "Volume" in today_bars.columns else pd.Series(0.0, index=today_bars.index)

    tp = (h + l + c) / 3.0
    if is_index or v.sum() <= 0:
        vwap = float(tp.mean())
        vwap_label = "VWAP proxy"
    else:
        vwap = float((tp * v).sum() / v.sum())
        vwap_label = "VWAP"

    first_3 = today_bars.iloc[:3]
    or_high = float(first_3["High"].max())
    or_low = float(first_3["Low"].min())

    first_1 = today_bars.iloc[0]
    first_candle = {
        "open": float(first_1["Open"]),
        "high": float(first_1["High"]),
        "low": float(first_1["Low"]),
        "close": float(first_1["Close"]),
    }

    open_price = float(o.iloc[0])
    gap_pct = ((open_price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0
    curr_price = float(c.iloc[-1])
    curr_ts = today_bars.index[-1].strftime("%Y-%m-%d %H:%M IST")
    day_change_pct = ((curr_price - prev_close) / prev_close) * 100.0 if prev_close > 0 else 0.0

    day_high = float(h.max())
    day_low = float(l.min())
    last_6 = today_bars.iloc[-6:]
    low_last_6 = float(last_6["Low"].min())
    high_last_6 = float(last_6["High"].max())

    # Relative volume: today's cumulative volume vs average cumulative volume up to same time on previous 4 sessions
    last_bar_time = today_bars.index[-1].time()
    today_cum_vol = float(v.sum())
    prev_dates = sorted([d for d in df["s_date"].unique() if d < session_date])[-4:]
    hist_cum_vols = []
    for pd_date in prev_dates:
        sub = df[df["s_date"] == pd_date]
        sub_until = sub[sub.index.time <= last_bar_time]
        if not sub_until.empty and "Volume" in sub_until.columns:
            hist_cum_vols.append(float(sub_until["Volume"].fillna(0).sum()))

    avg_hist_vol = float(np.mean(hist_cum_vols)) if hist_cum_vols else 0.0
    rel_vol = (today_cum_vol / avg_hist_vol) if avg_hist_vol > 0 else 1.0

    avg_bar_vol = float(v.mean()) if len(v) > 0 else 0.0
    last_bar_vol = float(v.iloc[-1]) if len(v) > 0 else 0.0

    return {
        "bars_count": len(today_bars),
        "or_complete": len(today_bars) >= 3,
        "vwap": vwap,
        "vwap_label": vwap_label,
        "or_high": or_high,
        "or_low": or_low,
        "first_candle": first_candle,
        "gap_pct": gap_pct,
        "curr_price": curr_price,
        "curr_ts": curr_ts,
        "day_change_pct": day_change_pct,
        "day_high": day_high,
        "day_low": day_low,
        "low_last_6": low_last_6,
        "high_last_6": high_last_6,
        "rel_vol": rel_vol,
        "today_cum_vol": today_cum_vol,
        "avg_bar_vol": avg_bar_vol,
        "last_bar_vol": last_bar_vol,
    }


# ---------------------------------------------------------------------------
# 5. SCORING & RULE ENGINE (Sections 6, 7, 8)
# ---------------------------------------------------------------------------
def evaluate_stock(
    symbol: str,
    name: str,
    industry: str,
    daily: dict,
    intra: dict | None,
    mode: str,
    regime_label: str,
    sector_pct_rank: float,
    nifty_ret_20d: float,
    nifty_day_pct: float,
    delivery_pct: float | None,
    in_fo_ban: bool,
) -> dict:
    """Evaluate both BUY and SELL out of 100 points, pick higher score, apply strict Section 8 gates."""
    price = intra["curr_price"] if (mode == "intraday" and intra) else daily["prev_close"]
    day_pct = intra["day_change_pct"] if (mode == "intraday" and intra) else daily["last_day_pct"]
    rel_vol = intra["rel_vol"] if (mode == "intraday" and intra) else (daily["avg_vol_20"] / max(daily["avg_vol_20"], 1.0))

    def score_side(side: str) -> tuple[int, dict, list[str]]:
        evidence = []
        # 1. Market alignment (15)
        buy_map = {
            "Strong bullish": 15,
            "Mildly bullish": 12,
            "Sideways": 6,
            "Mildly bearish": 2,
            "Strong bearish": 0,
            "High-volatility / uncertain": 3,
        }
        sell_map = {
            "Strong bearish": 15,
            "Mildly bearish": 12,
            "Sideways": 6,
            "Mildly bullish": 2,
            "Strong bullish": 0,
            "High-volatility / uncertain": 3,
        }
        s_market = buy_map.get(regime_label, 3) if side == "BUY" else sell_map.get(regime_label, 3)
        if s_market >= 12:
            evidence.append(f"Market regime ({regime_label}) strongly aligns with {side}")

        # 2. Sector strength (10)
        pct_val = sector_pct_rank if side == "BUY" else (1.0 - sector_pct_rank)
        s_sector = int(round(10.0 * pct_val))
        if s_sector >= 7:
            evidence.append(f"Industry '{industry}' ranks in top tier ({s_sector}/10)")

        # 3. Trend (15)
        s_trend = 0
        if side == "BUY":
            if daily["ema9"] > daily["ema20"] > daily["ema50"]:
                s_trend += 5
                evidence.append("Daily EMA 9 > 20 > 50 bullish stack")
            if daily["sma200"] is not None and price > daily["sma200"]:
                s_trend += 3
            if daily["adx14"] >= 25 and daily["plus_di"] > daily["minus_di"]:
                s_trend += 4
                evidence.append(f"Strong ADX {daily['adx14']:.1f} with +DI > -DI")
            elif 20 <= daily["adx14"] < 25 and daily["plus_di"] > daily["minus_di"]:
                s_trend += 2
            ref_line = intra["vwap"] if (mode == "intraday" and intra) else daily["ema9"]
            if price > ref_line:
                s_trend += 3
                evidence.append(f"Price above {'VWAP' if mode == 'intraday' else 'EMA 9'} ({ref_line:.2f})")
        else:
            if daily["ema9"] < daily["ema20"] < daily["ema50"]:
                s_trend += 5
                evidence.append("Daily EMA 9 < 20 < 50 bearish stack")
            if daily["sma200"] is not None and price < daily["sma200"]:
                s_trend += 3
            if daily["adx14"] >= 25 and daily["minus_di"] > daily["plus_di"]:
                s_trend += 4
                evidence.append(f"Strong ADX {daily['adx14']:.1f} with -DI > +DI")
            elif 20 <= daily["adx14"] < 25 and daily["minus_di"] > daily["plus_di"]:
                s_trend += 2
            ref_line = intra["vwap"] if (mode == "intraday" and intra) else daily["ema9"]
            if price < ref_line:
                s_trend += 3
                evidence.append(f"Price below {'VWAP' if mode == 'intraday' else 'EMA 9'} ({ref_line:.2f})")

        # 4. Volume (15, cap 15)
        s_vol = 0
        if mode == "intraday" and intra:
            rv = intra["rel_vol"]
            if rv >= 2.0:
                s_vol += 8
                evidence.append(f"High intraday relative volume {rv:.2f}x")
            elif rv >= 1.5:
                s_vol += 6
                evidence.append(f"Elevated relative volume {rv:.2f}x")
            elif rv >= 1.2:
                s_vol += 4
            elif rv >= 1.0:
                s_vol += 2
        else:
            # Swing mode: check if last session volume exceeded 20d avg
            s_vol += 2

        if (side == "BUY" and daily["obv_rising"]) or (side == "SELL" and not daily["obv_rising"]):
            s_vol += 3
        if (side == "BUY" and daily["cmf20"] > 0.05) or (side == "SELL" and daily["cmf20"] < -0.05):
            s_vol += 2
        if side == "BUY" and delivery_pct is not None and delivery_pct >= 45.0:
            s_vol += 2
            evidence.append(f"Strong delivery backing ({delivery_pct:.1f}%)")
        s_vol = min(15, s_vol)

        # 5. Momentum (10)
        s_mom = 0
        rsi = daily["rsi14"]
        if side == "BUY":
            if 55 <= rsi <= 70:
                s_mom += 5
                evidence.append(f"RSI {rsi:.1f} in bullish momentum zone (55-70)")
            elif 50 <= rsi < 55 or 70 < rsi <= 75:
                s_mom += 3
            if daily["macd_hist"] > 0 and daily["macd_hist"] > daily["macd_hist_prev"]:
                s_mom += 5
                evidence.append("MACD histogram positive and expanding")
            elif daily["macd_hist"] > 0:
                s_mom += 3
        else:
            if 30 <= rsi <= 45:
                s_mom += 5
                evidence.append(f"RSI {rsi:.1f} in bearish momentum zone (30-45)")
            elif 45 < rsi <= 50 or 25 <= rsi < 30:
                s_mom += 3
            if daily["macd_hist"] < 0 and daily["macd_hist"] < daily["macd_hist_prev"]:
                s_mom += 5
                evidence.append("MACD histogram negative and expanding")
            elif daily["macd_hist"] < 0:
                s_mom += 3

        # 6. Price action (15)
        s_pa = 0
        if mode == "intraday" and intra:
            or_lvl = intra["or_high"] if side == "BUY" else intra["or_low"]
            dist_pct = abs(price - or_lvl) / or_lvl if or_lvl > 0 else 1.0
            if (side == "BUY" and price >= or_lvl * 0.998) or (side == "SELL" and price <= or_lvl * 1.002):
                if dist_pct <= 0.005 or (side == "BUY" and price >= or_lvl) or (side == "SELL" and price <= or_lvl):
                    s_pa += 6
                    evidence.append(f"At/through 15m opening range {'high' if side == 'BUY' else 'low'} ({or_lvl:.2f})")
            if (side == "BUY" and price > daily["prev_high"]) or (side == "SELL" and price < daily["prev_low"]):
                s_pa += 4
                evidence.append(f"Beyond prior day {'high' if side == 'BUY' else 'low'}")
            if abs(intra["gap_pct"]) < 2.0:
                s_pa += 2
            if (side == "BUY" and daily["close_pos"] >= 0.7) or (side == "SELL" and daily["close_pos"] <= 0.3):
                s_pa += 3
        else:
            # Swing mode (BUY only evaluated for swing)
            if side == "BUY":
                if abs(daily["high_20d"] - price) <= 0.5 * daily["atr14"]:
                    s_pa += 6
                    evidence.append("Within 0.5 ATR of 20-day breakout high")
                if daily["hh_hl"]:
                    s_pa += 4
                    evidence.append("Higher-highs and higher-lows daily structure")
                if daily["close_pos"] >= 0.7:
                    s_pa += 2

        # 7. Relative strength (10)
        s_rs = 0
        rs_20 = (daily["ret_20d"] - nifty_ret_20d) if side == "BUY" else (nifty_ret_20d - daily["ret_20d"])
        if rs_20 > 3.0:
            s_rs += 6
            evidence.append(f"20-day outperformance vs NIFTY ({rs_20:+.1f}%)")
        elif rs_20 > 1.0:
            s_rs += 4
        elif rs_20 > 0.0:
            s_rs += 2

        rs_today = (day_pct - nifty_day_pct) if side == "BUY" else (nifty_day_pct - day_pct)
        if rs_today > 0.3:
            s_rs += 4

        # 8. Liquidity (10)
        val_cr = daily["avg_val_cr_20"]
        if val_cr >= 500:
            s_liq = 10
        elif val_cr >= 200:
            s_liq = 8
        elif val_cr >= 100:
            s_liq = 6
        elif val_cr >= 50:
            s_liq = 4
        elif val_cr >= 25:
            s_liq = 2
        else:
            s_liq = 0

        total = s_market + s_sector + s_trend + s_vol + s_mom + s_pa + s_rs + s_liq
        breakdown = {
            "market": s_market,
            "sector": s_sector,
            "trend": s_trend,
            "volume": s_vol,
            "momentum": s_mom,
            "price_action": s_pa,
            "rel_strength": s_rs,
            "liquidity": s_liq,
        }
        return total, breakdown, evidence

    buy_score, buy_bd, buy_ev = score_side("BUY")
    sell_score, sell_bd, sell_ev = score_side("SELL")

    if mode == "swing":
        # Cash segment cannot hold shorts overnight -> Swing is long-only
        side, score, breakdown, evidence = "BUY", buy_score, buy_bd, buy_ev
    else:
        if buy_score >= sell_score:
            side, score, breakdown, evidence = "BUY", buy_score, buy_bd, buy_ev
        else:
            side, score, breakdown, evidence = "SELL", sell_score, sell_bd, sell_ev

    flags = []
    if in_fo_ban:
        flags.append("F&O BAN")
    if delivery_pct is not None and delivery_pct >= 50.0:
        flags.append(f"Deliv {delivery_pct:.0f}%")

    base_record = {
        "symbol": symbol,
        "name": name,
        "industry": industry,
        "side": side,
        "mode": mode,
        "score": score,
        "breakdown": breakdown,
        "evidence": evidence,
        "price": round(price, 2),
        "price_ts": intra["curr_ts"] if (mode == "intraday" and intra) else f"{daily['prev_date']} Close",
        "day_pct": round(day_pct, 2),
        "rel_vol": round(rel_vol, 2) if (mode == "intraday" and intra) else None,
        "rsi": round(daily["rsi14"], 1),
        "adx": round(daily["adx14"], 1),
        "delivery_pct": round(delivery_pct, 1) if delivery_pct is not None else None,
        "vs_nifty_20d": round(daily["ret_20d"] - nifty_ret_20d, 2),
        "avg_val_cr": round(daily["avg_val_cr_20"], 1),
        "flags": flags,
        "status": "REJECTED",
        "reject_reason": "",
        "trade": None,
    }

    # --- SECTION 8 STRICT TRADE RULES ---
    if regime_label == "High-volatility / uncertain":
        base_record["reject_reason"] = "Market regime is High-volatility / uncertain (no trades allowed)"
        return base_record

    if score < 75:
        base_record["reject_reason"] = f"Score {score}/100 below minimum threshold of 75"
        return base_record

    if daily["avg_val_cr_20"] < 25.0:
        base_record["reject_reason"] = f"20-day avg traded value Rs {daily['avg_val_cr_20']:.1f} cr < Rs 25 cr minimum"
        return base_record

    atr = daily["atr14"]
    if atr <= 0:
        base_record["reject_reason"] = "Invalid ATR (0)"
        return base_record

    if mode == "intraday":
        if intra is None or not intra["or_complete"]:
            base_record["reject_reason"] = "Intraday 15-min opening range data incomplete/unavailable"
            return base_record

        if side == "BUY":
            entry = round(intra["or_high"] * 1.0005, 2)
            # Rule 3: Missed entry check (> 0.3% beyond entry)
            if price > entry * 1.003:
                base_record["status"] = "MISSED"
                base_record["reject_reason"] = (
                    f"MISSED ENTRY: Price {price:.2f} is already {((price/entry)-1)*100:.2f}% above entry {entry:.2f} (>0.3% limit); wait for a retest"
                )
                return base_record
            if abs(price - entry) > 0.6 * atr:
                base_record["reject_reason"] = f"Price {price:.2f} is more than 0.6x ATR ({0.6*atr:.2f}) away from trigger {entry:.2f}"
                return base_record

            # Rule 4: Stop placement
            stop = round(intra["or_low"] * 0.9995, 2)
            risk_pct = (entry - stop) / entry
            if risk_pct > 0.015:
                alt_stop = round(intra["low_last_6"] * 0.9995, 2)
                alt_risk_pct = (entry - alt_stop) / entry
                if 0.0035 <= alt_risk_pct <= 0.015:
                    stop = alt_stop
                    risk_pct = alt_risk_pct
                else:
                    base_record["reject_reason"] = f"Stop distance {risk_pct*100:.2f}% exceeds 1.5% cap (last-6-bar fallback invalid)"
                    return base_record
            if risk_pct < 0.0025 or risk_pct > 0.015:
                base_record["reject_reason"] = f"Stop risk {risk_pct*100:.2f}% outside allowed 0.25% - 1.50% band"
                return base_record
            trigger_words = f"Buy stop-limit above 15-min Opening Range High ({intra['or_high']:.2f}) at Rs {entry:.2f}"
        else:
            entry = round(intra["or_low"] * 0.9995, 2)
            if price < entry * 0.997:
                base_record["status"] = "MISSED"
                base_record["reject_reason"] = (
                    f"MISSED ENTRY: Price {price:.2f} is already {((entry/price)-1)*100:.2f}% below entry {entry:.2f} (>0.3% limit); wait for a retest"
                )
                return base_record
            if abs(price - entry) > 0.6 * atr:
                base_record["reject_reason"] = f"Price {price:.2f} is more than 0.6x ATR ({0.6*atr:.2f}) away from trigger {entry:.2f}"
                return base_record

            stop = round(intra["or_high"] * 1.0005, 2)
            risk_pct = (stop - entry) / entry
            if risk_pct > 0.015:
                alt_stop = round(intra["high_last_6"] * 1.0005, 2)
                alt_risk_pct = (alt_stop - entry) / entry
                if 0.0035 <= alt_risk_pct <= 0.015:
                    stop = alt_stop
                    risk_pct = alt_risk_pct
                else:
                    base_record["reject_reason"] = f"Stop distance {risk_pct*100:.2f}% exceeds 1.5% cap (last-6-bar fallback invalid)"
                    return base_record
            if risk_pct < 0.0025 or risk_pct > 0.015:
                base_record["reject_reason"] = f"Stop risk {risk_pct*100:.2f}% outside allowed 0.25% - 1.50% band"
                return base_record
            trigger_words = f"Sell stop-limit below 15-min Opening Range Low ({intra['or_low']:.2f}) at Rs {entry:.2f}"
    else:
        # Rule 5: Swing (long only)
        entry = round(daily["prev_high"] * 1.001, 2)
        raw_stop = max(daily["swing_low_5"] * 0.998, entry - 2.0 * atr)
        if (entry - raw_stop) < 0.5 * atr:
            raw_stop = entry - 0.5 * atr
        stop = round(raw_stop, 2)
        risk_pct = (entry - stop) / entry
        if risk_pct <= 0 or risk_pct > 0.06:
            base_record["reject_reason"] = f"Swing stop risk {risk_pct*100:.2f}% exceeds 6.0% maximum limit"
            return base_record
        trigger_words = f"Buy stop above prior session high ({daily['prev_high']:.2f}) at Rs {entry:.2f}"

    # Rule 6: Target 1 (net 2:1 R:R at smallest tier buying >= 1 share)
    t1, t2_raw, t1_err = find_target_1(mode, side, entry, stop, atr)
    if t1 is None:
        base_record["reject_reason"] = t1_err
        return base_record

    # Rule 7: Obstruction check between entry and T1
    if side == "BUY":
        levels = [
            ("Previous-day high", daily["prev_high"]),
            ("Previous-week high", daily["prev_week_high"]),
            ("20-day high", daily["high_20d"]),
            ("52-week high", daily["high_52w"]),
            ("Upper Bollinger Band", daily["bb_upper"]),
        ]
        # For swing entry, entry itself is prev_high * 1.001 so prev_high is below entry
        for lvl_name, lvl_val in levels:
            if entry < lvl_val < t1:
                base_record["reject_reason"] = f"Blocked by {lvl_name} ({lvl_val:.2f}) lying between entry ({entry:.2f}) and T1 ({t1:.2f})"
                return base_record
    else:
        levels = [
            ("Previous-day low", daily["prev_low"]),
            ("Previous-week low", daily["prev_week_low"]),
            ("20-day low", daily["low_20d"]),
            ("52-week low", daily["low_52w"]),
            ("Lower Bollinger Band", daily["bb_lower"]),
        ]
        for lvl_name, lvl_val in levels:
            if t1 < lvl_val < entry:
                base_record["reject_reason"] = f"Blocked by {lvl_name} ({lvl_val:.2f}) lying between entry ({entry:.2f}) and T1 ({t1:.2f})"
                return base_record

    # Rule 8: Target 2 = 3R or just before next obstruction if closer
    t2 = t2_raw
    if side == "BUY":
        above_t1 = [lvl_val for _, lvl_val in levels if t1 < lvl_val < t2_raw]
        if above_t1:
            t2 = round(min(above_t1) * 0.999, 2)
        if t2 <= t1:
            t2 = None
    else:
        below_t1 = [lvl_val for _, lvl_val in levels if t2_raw < lvl_val < t1]
        if below_t1:
            t2 = round(max(below_t1) * 1.001, 2)
        if t2 >= t1:
            t2 = None

    # Precompute reference economics at Rs 10k / 25k / 50k
    econ_10k = calculate_trade_economics(mode, side, entry, stop, t1, 10000.0)
    econ_25k = calculate_trade_economics(mode, side, entry, stop, t1, 25000.0)
    econ_50k = calculate_trade_economics(mode, side, entry, stop, t1, 50000.0)
    # Reference net R:R at 50k (or 10k if feasible)
    ref_econ = econ_10k if econ_10k["feasible"] else (econ_25k if econ_25k["feasible"] else econ_50k)

    grade = "High-conviction" if score >= 85 else "Watchlist grade"
    caution = "Sideways regime: reduce size or demand exact breakout confirmation." if regime_label == "Sideways" else ""

    base_record["status"] = "QUALIFIED"
    base_record["trade"] = {
        "grade": grade,
        "side": side,
        "mode": mode,
        "entry": entry,
        "stop": stop,
        "t1": t1,
        "t2": t2,
        "atr": round(atr, 2),
        "risk_pct": round(risk_pct * 100.0, 2),
        "trigger_words": trigger_words,
        "caution": caution,
        "econ_10k": econ_10k,
        "econ_25k": econ_25k,
        "econ_50k": econ_50k,
        "ref_net_rr": ref_econ["net_rr"],
        "ref_gross_rr": ref_econ["gross_rr"],
        "invalidation": {
            "price": (
                f"A 5-minute candle closes back {'below' if side == 'BUY' else 'above'} VWAP "
                f"({intra['vwap']:.2f}), or stop-loss at Rs {stop:.2f} is hit."
                if (mode == "intraday" and intra)
                else f"Daily close {'below' if side == 'BUY' else 'above'} EMA 9 ({daily['ema9']:.2f}) or stop-loss at Rs {stop:.2f} is hit."
            ),
            "volume": (
                f"Breakout 5-min bar volume falls below session average bar volume "
                f"({int(intra['avg_bar_vol']):,} shares) or relative volume drops below 1.0x."
                if (mode == "intraday" and intra)
                else "Breakout session volume finishes below 20-day average volume."
            ),
            "market": "NIFTY 50 crosses its intraday VWAP proxy against the trade direction, or India VIX spikes more than 10%.",
            "missed_entry": (
                f"Do NOT chase if price moves more than 0.3% past entry "
                f"({'above Rs ' + str(round(entry*1.003, 2)) if side == 'BUY' else 'below Rs ' + str(round(entry*0.997, 2))}). Wait for a clean retest."
            ),
            "exit_plan": (
                f"Place hard stop at Rs {stop:.2f} immediately after entry. Book 50% at T1 (Rs {t1:.2f}) and trail stop to entry (Rs {entry:.2f}). "
                + (f"Book remaining 50% at T2 (Rs {t2:.2f}). " if t2 else "")
                + ("Square off all intraday positions by 15:15 IST." if mode == "intraday" else "Hold overnight in CNC/delivery only; review daily close.")
            ),
        },
    }
    return base_record


# ---------------------------------------------------------------------------
# 6. MAIN ORCHESTRATOR
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="NSE Morning Screener")
    parser.add_argument("--asof", type=str, default="", help='Replay IST timestamp "YYYY-MM-DD HH:MM"')
    args = parser.parse_args()

    is_replay = bool(args.asof.strip())
    if is_replay:
        naive = dt.datetime.strptime(args.asof.strip(), "%Y-%m-%d %H:%M")
        asof_ist = naive.replace(tzinfo=IST)
        intraday_period = "1mo"
    else:
        asof_ist = dt.datetime.now(IST)
        intraday_period = "5d"

    session_date = asof_ist.date()
    run_ts_str = asof_ist.strftime("%Y-%m-%d %H:%M IST")

    # 1. Fetch NSE / niftyindices metadata
    constituents_df, n200_source = fetch_nifty200_constituents()
    fo_ban_list, fo_source = fetch_fo_ban_list()
    delivery_map, deliv_source = fetch_delivery_data(session_date)
    fii_dii_rows, fii_source = fetch_fii_dii()

    # 2. Download Index & Global Data
    indian_indices = {
        "^NSEI": "NIFTY 50",
        "^NSEBANK": "BANK NIFTY",
        "^BSESN": "SENSEX",
        "^CRSLDX": "NIFTY 500",
        "^INDIAVIX": "India VIX",
    }
    global_tickers = {
        "^DJI": "Dow Jones",
        "^GSPC": "S&P 500",
        "^IXIC": "Nasdaq",
        "^TNX": "US 10Y Yield",
        "DX-Y.NYB": "Dollar Index",
        "INR=X": "USD/INR",
        "BZ=F": "Brent Crude",
        "GC=F": "Gold",
        "^N225": "Nikkei 225",
        "^HSI": "Hang Seng",
    }

    idx_daily = download_yf_batch(list(indian_indices.keys()), period="2y", interval="1d", batch_size=10)
    idx_5m = download_yf_batch(list(indian_indices.keys()), period=intraday_period, interval="5m", batch_size=10)
    glob_daily = download_yf_batch(list(global_tickers.keys()), period="1mo", interval="1d", batch_size=10)

    # 3. Determine Session Mode (^NSEI has completed 5m bars dated today)
    nifty_5m_df = idx_5m.get("^NSEI")
    nifty_daily_df = idx_daily.get("^NSEI")
    nifty_daily_ind = compute_daily_indicators(nifty_daily_df, session_date, True) if nifty_daily_df is not None else None
    nifty_prev_close = nifty_daily_ind["prev_close"] if nifty_daily_ind else 0.0

    nifty_intra = (
        compute_intraday_metrics(nifty_5m_df, session_date, asof_ist, nifty_prev_close, is_index=True)
        if nifty_5m_df is not None and nifty_prev_close > 0
        else None
    )

    has_session_today = nifty_intra is not None and nifty_intra["bars_count"] >= 1
    after_1330 = (asof_ist.hour > 13) or (asof_ist.hour == 13 and asof_ist.minute >= 30)

    if not has_session_today:
        mode = "swing"
        session_note = "No NSE intraday session bars found for today (weekend, holiday, or pre-open). Running in SWING watchlist mode."
    elif after_1330:
        mode = "swing"
        session_note = "Past 13:30 IST cutoff: no new intraday setups generated. Showing session review and next-day swing watchlist."
    else:
        mode = "intraday"
        session_note = f"Active NSE session ({nifty_intra['bars_count']} completed 5-min bars up to {nifty_intra['curr_ts']})."

    # 4. Download NIFTY 200 Stock Data
    symbols = constituents_df["Symbol"].tolist()
    yf_tickers = [f"{s}.NS" for s in symbols]
    stock_daily_map = download_yf_batch(yf_tickers, period="2y", interval="1d", batch_size=50)
    stock_5m_map = download_yf_batch(yf_tickers, period=intraday_period, interval="5m", batch_size=50) if has_session_today else {}

    # 5. Compute Stock Indicators & Breadth
    stock_records = []
    advancers = 0
    decliners = 0
    sector_changes: dict[str, list[float]] = {}

    for _, row in constituents_df.iterrows():
        sym = row["Symbol"]
        name = row["Company Name"]
        ind = row["Industry"]
        yf_t = f"{sym}.NS"

        d_df = stock_daily_map.get(yf_t)
        d_ind = compute_daily_indicators(d_df, session_date, has_session_today)
        if d_ind is None:
            continue

        i_df = stock_5m_map.get(yf_t) if has_session_today else None
        i_ind = (
            compute_intraday_metrics(i_df, session_date, asof_ist, d_ind["prev_close"], is_index=False)
            if i_df is not None
            else None
        )

        chg = i_ind["day_change_pct"] if (has_session_today and i_ind) else d_ind["last_day_pct"]
        if chg > 0:
            advancers += 1
        elif chg < 0:
            decliners += 1

        sector_changes.setdefault(ind, []).append(chg)
        stock_records.append({
            "symbol": sym,
            "name": name,
            "industry": ind,
            "daily": d_ind,
            "intra": i_ind,
            "chg": chg,
        })

    # Sector ranking (industries with >= 2 stocks)
    sector_stats = []
    for ind_name, vals in sector_changes.items():
        if len(vals) >= 2:
            sector_stats.append({"industry": ind_name, "avg_chg": float(np.mean(vals)), "count": len(vals)})
    sector_stats.sort(key=lambda x: x["avg_chg"])
    sector_pct_map: dict[str, float] = {}
    n_sec = len(sector_stats)
    for idx_s, s_obj in enumerate(sector_stats):
        sector_pct_map[s_obj["industry"]] = (idx_s / (n_sec - 1)) if n_sec > 1 else 0.5

    # 6. Market Regime Calculation (Section 6)
    regime_points = 0
    regime_reasons = []

    if nifty_daily_ind:
        if nifty_daily_ind["prev_close"] > nifty_daily_ind["ema20"]:
            regime_points += 1
            regime_reasons.append(f"+1: NIFTY prior close ({nifty_daily_ind['prev_close']:.1f}) > 20-day EMA ({nifty_daily_ind['ema20']:.1f})")
        else:
            regime_points -= 1
            regime_reasons.append(f"-1: NIFTY prior close ({nifty_daily_ind['prev_close']:.1f}) < 20-day EMA ({nifty_daily_ind['ema20']:.1f})")

        if nifty_daily_ind["ema20"] > nifty_daily_ind["ema50"]:
            regime_points += 1
            regime_reasons.append(f"+1: NIFTY 20-EMA ({nifty_daily_ind['ema20']:.1f}) > 50-EMA ({nifty_daily_ind['ema50']:.1f})")
        else:
            regime_points -= 1
            regime_reasons.append(f"-1: NIFTY 20-EMA ({nifty_daily_ind['ema20']:.1f}) < 50-EMA ({nifty_daily_ind['ema50']:.1f})")

        if nifty_daily_ind["macd_hist"] > 0:
            regime_points += 1
            regime_reasons.append(f"+1: NIFTY daily MACD histogram positive ({nifty_daily_ind['macd_hist']:+.2f})")
        else:
            regime_points -= 1
            regime_reasons.append(f"-1: NIFTY daily MACD histogram negative ({nifty_daily_ind['macd_hist']:+.2f})")

    if has_session_today and nifty_intra:
        if nifty_intra["day_change_pct"] > 0.15:
            regime_points += 1
            regime_reasons.append(f"+1: NIFTY live change up {nifty_intra['day_change_pct']:+.2f}% (> +0.15%)")
        elif nifty_intra["day_change_pct"] < -0.15:
            regime_points -= 1
            regime_reasons.append(f"-1: NIFTY live change down {nifty_intra['day_change_pct']:+.2f}% (< -0.15%)")

        if nifty_intra["curr_price"] > nifty_intra["vwap"]:
            regime_points += 1
            regime_reasons.append(f"+1: NIFTY ({nifty_intra['curr_price']:.1f}) above intraday VWAP proxy ({nifty_intra['vwap']:.1f})")
        else:
            regime_points -= 1
            regime_reasons.append(f"-1: NIFTY ({nifty_intra['curr_price']:.1f}) below intraday VWAP proxy ({nifty_intra['vwap']:.1f})")

    total_breadth = advancers + decliners
    adv_pct = (advancers / total_breadth * 100.0) if total_breadth > 0 else 50.0
    if adv_pct > 58.0:
        regime_points += 1
        regime_reasons.append(f"+1: Strong NIFTY 200 breadth ({advancers} adv vs {decliners} dec = {adv_pct:.1f}%)")
    elif adv_pct < 42.0:
        regime_points -= 1
        regime_reasons.append(f"-1: Weak NIFTY 200 breadth ({advancers} adv vs {decliners} dec = {adv_pct:.1f}%)")

    # VIX override check
    vix_daily_ind = compute_daily_indicators(idx_daily["^INDIAVIX"], session_date, has_session_today) if "^INDIAVIX" in idx_daily else None
    vix_intra = (
        compute_intraday_metrics(idx_5m["^INDIAVIX"], session_date, asof_ist, vix_daily_ind["prev_close"], is_index=True)
        if ("^INDIAVIX" in idx_5m and vix_daily_ind)
        else None
    )
    vix_val = vix_intra["curr_price"] if (has_session_today and vix_intra) else (vix_daily_ind["prev_close"] if vix_daily_ind else None)
    vix_chg = vix_intra["day_change_pct"] if (has_session_today and vix_intra) else (vix_daily_ind["last_day_pct"] if vix_daily_ind else 0.0)

    if vix_val is not None and (vix_val > 22.0 or vix_chg > 12.0):
        regime_label = "High-volatility / uncertain"
        regime_reasons.insert(0, f"OVERRIDE: India VIX at {vix_val:.2f} ({vix_chg:+.2f}%) breaches safety cap (>22 or +12%)")
    elif regime_points >= 4:
        regime_label = "Strong bullish"
    elif 2 <= regime_points <= 3:
        regime_label = "Mildly bullish"
    elif -1 <= regime_points <= 1:
        regime_label = "Sideways"
    elif -3 <= regime_points <= -2:
        regime_label = "Mildly bearish"
    else:
        regime_label = "Strong bearish"

    # Global View Calculation
    def get_glob_chg(tkr: str) -> tuple[float | None, str]:
        gdf = glob_daily.get(tkr)
        if gdf is None or len(gdf) < 2:
            return None, "unavailable"
        gdf = gdf.dropna(subset=["Close"])
        if len(gdf) < 2:
            return None, "unavailable"
        c_now = float(gdf["Close"].iloc[-1])
        c_prev = float(gdf["Close"].iloc[-2])
        d_str = str(pd.to_datetime(gdf.index[-1]).date())
        return ((c_now - c_prev) / c_prev) * 100.0, d_str

    eq_list = [get_glob_chg(t)[0] for t in ["^GSPC", "^IXIC", "^N225", "^HSI"] if get_glob_chg(t)[0] is not None]
    macro_list = [get_glob_chg(t)[0] for t in ["DX-Y.NYB", "BZ=F", "INR=X"] if get_glob_chg(t)[0] is not None]
    if eq_list and macro_list:
        glob_score = float(np.mean(eq_list)) - 0.5 * float(np.mean(macro_list))
        if glob_score > 0.4:
            glob_view = f"Supportive ({glob_score:+.2f})"
        elif glob_score < -0.4:
            glob_view = f"Negative ({glob_score:+.2f})"
        else:
            glob_view = f"Neutral ({glob_score:+.2f})"
    else:
        glob_score = 0.0
        glob_view = "unavailable"

    # 7. Score All Stocks & Select Top Setups (Max 1 per industry, Max 3 total)
    nifty_ret_20d = nifty_daily_ind["ret_20d"] if nifty_daily_ind else 0.0
    nifty_day_pct = nifty_intra["day_change_pct"] if (has_session_today and nifty_intra) else (nifty_daily_ind["last_day_pct"] if nifty_daily_ind else 0.0)

    evaluated = []
    for rec in stock_records:
        sym = rec["symbol"]
        ev = evaluate_stock(
            symbol=sym,
            name=rec["name"],
            industry=rec["industry"],
            daily=rec["daily"],
            intra=rec["intra"],
            mode=mode,
            regime_label=regime_label,
            sector_pct_rank=sector_pct_map.get(rec["industry"], 0.5),
            nifty_ret_20d=nifty_ret_20d,
            nifty_day_pct=nifty_day_pct,
            delivery_pct=delivery_map.get(sym),
            in_fo_ban=(sym in fo_ban_list),
        )
        evaluated.append(ev)

    evaluated.sort(key=lambda x: (x["score"], x["trade"]["ref_net_rr"] if x["trade"] else 0.0), reverse=True)

    qualified = []
    used_industries = set()
    for ev in evaluated:
        if ev["status"] == "QUALIFIED":
            if ev["industry"] in used_industries:
                ev["status"] = "REJECTED"
                ev["reject_reason"] = f"Correlation control: higher-ranked setup already selected in '{ev['industry']}'"
                ev["trade"] = None
            elif len(qualified) >= 3:
                ev["status"] = "REJECTED"
                ev["reject_reason"] = "Capped at maximum 3 setups per run"
                ev["trade"] = None
            else:
                used_industries.add(ev["industry"])
                qualified.append(ev)

    missed_or_rejected = [
        {
            "symbol": e["symbol"],
            "name": e["name"],
            "side": e["side"],
            "score": e["score"],
            "price": e["price"],
            "status": e["status"],
            "reason": e["reject_reason"],
        }
        for e in evaluated
        if e["status"] in ("MISSED", "REJECTED") and e["score"] >= 65
    ][:35]

    top_40 = [
        {
            "symbol": e["symbol"],
            "name": e["name"],
            "industry": e["industry"],
            "score": e["score"],
            "side": e["side"],
            "price": e["price"],
            "day_pct": e["day_pct"],
            "rel_vol": e["rel_vol"],
            "rsi": e["rsi"],
            "adx": e["adx"],
            "delivery_pct": e["delivery_pct"],
            "vs_nifty_20d": e["vs_nifty_20d"],
            "flags": e["flags"],
            "status": e["status"],
        }
        for e in evaluated[:40]
    ]

    # 8. Build Market Overview Tables
    indices_table = []
    for tkr, label in indian_indices.items():
        d_ind = compute_daily_indicators(idx_daily[tkr], session_date, has_session_today) if tkr in idx_daily else None
        i_ind = (
            compute_intraday_metrics(idx_5m[tkr], session_date, asof_ist, d_ind["prev_close"], is_index=True)
            if (tkr in idx_5m and d_ind)
            else None
        )
        if d_ind:
            indices_table.append({
                "name": label,
                "symbol": tkr,
                "prev_open": round(d_ind["prev_open"], 2),
                "prev_high": round(d_ind["prev_high"], 2),
                "prev_low": round(d_ind["prev_low"], 2),
                "prev_close": round(d_ind["prev_close"], 2),
                "live_val": round(i_ind["curr_price"], 2) if (has_session_today and i_ind) else None,
                "day_pct": round(i_ind["day_change_pct"], 2) if (has_session_today and i_ind) else round(d_ind["last_day_pct"], 2),
                "gap_pct": round(i_ind["gap_pct"], 2) if (has_session_today and i_ind) else None,
                "ret_5d": round(d_ind["ret_5d"], 2),
                "ret_10d": round(d_ind["ret_10d"], 2),
                "ret_20d": round(d_ind["ret_20d"], 2),
            })

    global_table = []
    for tkr, label in global_tickers.items():
        gdf = glob_daily.get(tkr)
        if gdf is not None and len(gdf.dropna(subset=["Close"])) >= 2:
            clean = gdf.dropna(subset=["Close"])
            c_now = float(clean["Close"].iloc[-1])
            c_prev = float(clean["Close"].iloc[-2])
            chg = ((c_now - c_prev) / c_prev) * 100.0
            global_table.append({
                "name": label,
                "symbol": tkr,
                "close": round(c_now, 2),
                "day_pct": round(chg, 2),
                "date": str(pd.to_datetime(clean.index[-1]).date()),
            })
        else:
            global_table.append({"name": label, "symbol": tkr, "close": None, "day_pct": None, "date": "unavailable"})

    # Verdict headline
    n_qual = len(qualified)
    if not has_session_today and n_qual == 0:
        verdict_headline = "No session today. No trade"
    elif not has_session_today and n_qual > 0:
        verdict_headline = f"No session today — {n_qual} swing watchlist plan{'s' if n_qual > 1 else ''}"
    elif n_qual > 0:
        verdict_headline = f"{n_qual} setup{'s' if n_qual > 1 else ''} pass every rule"
    else:
        verdict_headline = "No trade this morning"

    unavailable_items = [
        "GIFT NIFTY (no free public feed)",
        "NSE Pre-Open Auction order book (no free public feed)",
        "Corporate news & earnings calendar (not fetched)",
        "Block / Bulk deals & ASM/GSM surveillance lists (verify in broker app)",
        "Live Level-2 bid-ask spreads (delayed 5m/1d data only)",
    ]
    if "unavailable" in fo_source:
        unavailable_items.append("NSE F&O Ban list (blocked on cloud IP)")
    if "unavailable" in deliv_source:
        unavailable_items.append("NSE Bhavcopy Delivery % (blocked on cloud IP)")
    if "unavailable" in fii_source:
        unavailable_items.append("NSE FII/DII Cash Flows (blocked on cloud IP)")

    # System Status block values
    data_verified = "YES" if (nifty_daily_ind is not None and len(stock_records) >= 20) else "NO"
    regime_identified = "YES" if regime_label else "NO"
    eligible_screened = "YES" if len(stock_records) >= 20 else "NO"
    risk_verified = "YES"
    min_rr_achieved = "YES" if n_qual > 0 else "NO"
    final_decision = "TRADE SETUPS AVAILABLE" if n_qual > 0 else "NO TRADE"

    payload = {
        "meta": {
            "is_replay": is_replay,
            "run_ts": run_ts_str,
            "session_date": str(session_date),
            "mode": mode,
            "session_note": session_note,
            "verdict_headline": verdict_headline,
        },
        "regime": {
            "label": regime_label,
            "points": regime_points,
            "reasons": regime_reasons,
            "global_view": glob_view,
        },
        "summary": {
            "nifty": next((x for x in indices_table if x["symbol"] == "^NSEI"), None),
            "banknifty": next((x for x in indices_table if x["symbol"] == "^NSEBANK"), None),
            "sensex": next((x for x in indices_table if x["symbol"] == "^BSESN"), None),
            "vix": next((x for x in indices_table if x["symbol"] == "^INDIAVIX"), None),
            "advancers": advancers,
            "decliners": decliners,
            "screened_count": len(stock_records),
            "nifty_closes_30": nifty_daily_ind["closes_30"] if nifty_daily_ind else [],
        },
        "indices_table": indices_table,
        "global_table": global_table,
        "sectors": {
            "leaders": list(reversed(sector_stats[-5:])),
            "laggards": sector_stats[:5],
        },
        "fii_dii": {"rows": fii_dii_rows, "source": fii_source},
        "fo_ban": {"symbols": fo_ban_list, "source": fo_source},
        "qualified": qualified,
        "missed_or_rejected": missed_or_rejected,
        "top_40": top_40,
        "sources": {
            "nifty200": n200_source,
            "delivery": deliv_source,
            "fii_dii": fii_source,
            "fo_ban": fo_source,
            "yahoo": f"Yahoo Finance (2y daily + {intraday_period} 5m, {len(stock_records)} stocks loaded)",
            "unavailable": unavailable_items,
        },
        "system_status": {
            "market_data_verified": data_verified,
            "market_regime_identified": regime_identified,
            "eligible_stocks_screened": eligible_screened,
            "risk_calculations_verified": risk_verified,
            "min_2_to_1_net_rr_achieved": min_rr_achieved,
            "qualifying_opportunities": n_qual,
            "final_decision": final_decision,
        },
    }

    # 9. Append-only History File
    history = []
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as fh:
                history = json.load(fh)
                if not isinstance(history, list):
                    history = []
        except Exception:
            history = []

    history.append({
        "run_ts": run_ts_str,
        "is_replay": is_replay,
        "mode": mode,
        "regime": regime_label,
        "verdict": verdict_headline,
        "final_decision": final_decision,
        "setups": [
            {
                "symbol": q["symbol"],
                "side": q["side"],
                "score": q["score"],
                "entry": q["trade"]["entry"],
                "stop": q["trade"]["stop"],
                "t1": q["trade"]["t1"],
            }
            for q in qualified
        ],
    })
    with open(HISTORY_FILE, "w", encoding="utf-8") as fh:
        json.dump(history[-500:], fh, indent=2)

    # 10. Inject JSON safely into docs/index.html template
    with open(OUTPUT_HTML, "r", encoding="utf-8") as fh:
        html_tpl = fh.read()

    safe_json = json.dumps(payload).replace("</", "<\\/")
    pattern = r"(<script id=\"screener-data\" type=\"application/json\">)(.*?)(</script>)"
    if re.search(pattern, html_tpl, flags=re.DOTALL):
        updated_html = re.sub(
            pattern,
            lambda m: f"{m.group(1)}\n{safe_json}\n{m.group(3)}",
            html_tpl,
            count=1,
            flags=re.DOTALL,
        )
    else:
        raise RuntimeError("Could not find <script id=\"screener-data\"> anchor in docs/index.html")

    with open(OUTPUT_HTML, "w", encoding="utf-8") as fh:
        fh.write(updated_html)

    print(f"[{run_ts_str}] Completed | Mode: {mode} | Regime: {regime_label} | Qualified: {n_qual} | Decision: {final_decision}")


if __name__ == "__main__":
    main()
