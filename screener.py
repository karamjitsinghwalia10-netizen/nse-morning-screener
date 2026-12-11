#!/usr/bin/env python3
"""
NSE All-Day Screener — Quantitative Equity Analysis, Risk Engine & Push Alerts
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
LIVE_URL = "https://karamjitsinghwalia10-netizen.github.io/nse-morning-screener/"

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
# 1. COST & POSITION SIZING ENGINE
# ---------------------------------------------------------------------------
def calculate_trade_economics(mode: str, side: str, entry: float, stop: float, target: float, capital: float) -> dict:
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
    risk_ps = abs(entry - stop)
    if risk_ps <= 0:
        return None, None, "Zero stop distance"

    min_cap_for_1_share = max(entry * 1.05, risk_ps * 110.0)
    tiers = [10000.0, 25000.0, 50000.0, 100000.0, 250000.0, 500000.0, 1000000.0, min_cap_for_1_share]
    tiers = sorted(set(t for t in tiers if t >= entry and int(math.floor((0.01 * t) / risk_ps)) >= 1))
    ref_capital = tiers[0] if tiers else min_cap_for_1_share

    max_dist = (0.9 * atr) if mode == "intraday" else (3.0 * atr)
    step = entry * 0.0005
    direction = 1.0 if side == "BUY" else -1.0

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
# 2. NSE & NIFTYINDICES DATA FETCHERS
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
                df[col] = df[col].
