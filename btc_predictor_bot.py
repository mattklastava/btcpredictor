#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Polymarket-style BTC 5-Minute Up/Down Prediction AI — Telegram Bot
=================================================================
- Markets are UTC clock-aligned 5-minute windows (00, 05, 10 ...), matching
  Polymarket US's "Bitcoin Up or Down" 5-minute series.
- Prices come from Binance BTCUSDT spot (Polymarket's BTC markets track the
  live BTC spot price; this is the closest public 1:1 feed).
- A prediction is generated ONCE per market, when remaining time first enters
  the [120s, 90s] band (3:00 - 3:30 before the close).
- Only data available at the prediction instant is used (forming candle is
  rebuilt from the live price; no lookahead).
- Settlement records the price at the exact window boundary (open of the next
  1m candle) and compares against the market start price.

DISCLAIMER: Educational tool. Not financial advice. No accuracy is guaranteed.
"""

import asyncio
import json
import logging
import math
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone

import aiohttp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from telegram import Update, BotCommand
from telegram.constants import ParseMode
from telegram.ext import Application, CommandHandler, ContextTypes

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BOT_TOKEN     = os.environ.get("BOT_TOKEN", "")
BINANCE_BASE  = os.environ.get("BINANCE_BASE", "https://api.binance.com")
SYMBOL        = "BTCUSDT"
WINDOW_SEC    = 300                      # 5-minute market
PRED_LOW_S    = 90                      # earliest remaining-seconds allowed
PRED_HIGH_S   = 120                     # trigger when remaining <= this
KLINE_LIMIT   = 200                     # 1m candles for indicator math
NO_SIGNAL_THRESHOLD = 0.15              # |score| below this -> NO CLEAR SIGNAL
VOLATILITY_AMP_CUTOFF = 1.0             # ATR% above which we demand stronger signal
DB_PATH       = os.environ.get("DB_PATH", "btc_predictions.db")
CHART_PATH    = "chart_latest.png"

# Weights for each directional indicator (tune to taste / backtest results)
WEIGHTS = {
    "RSI(14)":         1.0,
    "MACD":            1.2,
    "EMA 9/21":        1.1,
    "SMA 50":          0.6,
    "Bollinger":       0.8,
    "VWAP":            1.0,
    "Volume":          0.7,
    "Candle Pattern":  0.9,
    "Support/Resist":  0.9,
    "Momentum ROC-3":  1.0,
}

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO
)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("btcbot")

# --------------------------------------------------------------------------- #
# Persistence (SQLite)
# --------------------------------------------------------------------------- #
_db = sqlite3.connect(DB_PATH, check_same_thread=False)
_db_lock = threading.Lock()
_db.execute("""CREATE TABLE IF NOT EXISTS predictions (
    market_id     TEXT PRIMARY KEY,        -- '<window_start>' or with -manual tag
    window_start  INTEGER, window_end INTEGER,
    mode          TEXT,                   -- 'scheduled' | 'manual'
    start_price   REAL, predict_ts REAL, price_at_pred REAL,
    decision      TEXT,                   -- 'UP' | 'DOWN' | 'NO CLEAR SIGNAL'
    prob_up REAL, prob_down REAL, confidence REAL, score REAL,
    indicator_votes TEXT,                 -- JSON {name: vote}
    close_price   REAL, outcome TEXT,     -- 'UP' | 'DOWN'
    settled       INTEGER DEFAULT 0,
    created_at    REAL
)""")
_db.execute("""CREATE TABLE IF NOT EXISTS subscribers (chat_id INTEGER PRIMARY KEY)""")
_db.commit()

def db_exec(sql, params=(), fetch=False):
    with _db_lock:
        cur = _db.execute(sql, params)
        _db.commit()
        if fetch:
            return cur.fetchall()
        return None

def get_subscribers():
    return [r[0] for r in db_exec("SELECT chat_id FROM subscribers", fetch=True)]

# --------------------------------------------------------------------------- #
# Live price buffer (1-second resolution, ~25 min retention)
# --------------------------------------------------------------------------- #
class PriceBuffer:
    def __init__(self):
        self.data = {}   # ts(int s) -> price
        self.last = None
    def put(self, ts, price):
        self.data[int(ts)] = float(price)
        self.last = float(price)
        cutoff = ts - 1500
        self.data = {t: p for t, p in self.data.items() if t >= cutoff}
    def at_or_before(self, ts, tol=8):
        ts = int(ts)
        for t in range(ts, ts - tol, -1):
            if t in self.data:
                return self.data[t]
        return None

PRICES = PriceBuffer()

async def fetch_live_price(session):
    """Fetch a fresh BTC/USD spot quote, using independent public providers."""
    providers = (
        ("Coinbase", "https://api.coinbase.com/v2/prices/BTC-USD/spot", "coinbase"),
        ("Kraken", "https://api.kraken.com/0/public/Ticker", "kraken"),
    )
    errors = []
    for name, url, kind in providers:
        try:
            params = {"pair": "XBTUSD"} if kind == "kraken" else None
            timeout = aiohttp.ClientTimeout(total=5)
            async with session.get(url, params=params, timeout=timeout) as r:
                r.raise_for_status()
                payload = await r.json()
            if kind == "coinbase":
                price = float(payload["data"]["amount"])
            else:
                if payload.get("error"):
                    raise RuntimeError(",".join(payload["error"]))
                ticker = next(iter(payload["result"].values()))
                price = float(ticker["c"][0])
            if not math.isfinite(price) or price <= 0:
                raise ValueError(f"invalid price: {price}")
            PRICES.put(time.time(), price)
            return price
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError("All live BTC price providers failed: " + "; ".join(errors))


async def price_poller():
    """Poll independent public BTC/USD feeds and keep the latest valid quote."""
    timeout = aiohttp.ClientTimeout(total=6)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        while True:
            try:
                await fetch_live_price(session)
            except Exception as exc:
                log.warning("live price poll failed: %s", exc)
            await asyncio.sleep(1)

# --------------------------------------------------------------------------- #
# Market data fetch (no lookahead)
# --------------------------------------------------------------------------- #
async def fetch_klines(session):
    async with session.get(f"{BINANCE_BASE}/api/v3/klines",
                           params={"symbol": SYMBOL, "interval": "1m",
                                   "limit": KLINE_LIMIT}) as r:
        r.raise_for_status()
        raw = await r.json()
    now_ms = time.time() * 1000
    out = []
    for k in raw:
        c = {"open_time": k[0], "open": float(k[1]), "high": float(k[2]),
             "low": float(k[3]), "close": float(k[4]), "volume": float(k[5]),
             "close_time": k[6], "closed": k[6] < now_ms}
        # sanity: drop anything that fully closes in the future (should not happen)
        if c["open_time"] > now_ms:
            continue
        out.append(c)
    return out

def rebuild_forming_candle(candles, live_price):
    """Replace the still-forming candle's close with the LIVE price known at
    this exact instant. This is the key anti-lookahead measure."""
    if not candles:
        return
    last = candles[-1]
    if not last["closed"]:
        last["close"] = live_price
        last["high"] = max(last["high"], live_price)
        last["low"]  = min(last["low"], live_price)
    return last

async def price_at_window_boundary(session, boundary_ts):
    """Price at an exact UTC second boundary: the OPEN of the 1m candle that
    starts at that boundary (== Polymarket-style snapshot)."""
    try:
        async with session.get(f"{BINANCE_BASE}/api/v3/klines",
                               params={"symbol": SYMBOL, "interval": "1m",
                                       "startTime": int(boundary_ts) * 1000,
                                       "limit": 1}) as r:
            raw = await r.json()
        if raw and int(raw[0][0]) == int(boundary_ts) * 1000:
            return float(raw[0][1])
    except Exception:
        pass
    return PRICES.at_or_before(boundary_ts)

# --------------------------------------------------------------------------- #
# Technical indicator engine
# --------------------------------------------------------------------------- #
def ema(vals, period):
    vals = np.asarray(vals, dtype=float)
    a = 2.0 / (period + 1)
    out = np.empty_like(vals)
    out[0] = vals[0]
    for i in range(1, len(vals)):
        out[i] = a * vals[i] + (1 - a) * out[i - 1]
    return out

def rsi(closes, period=14):
    if len(closes) < period + 1:
        return 50.0
    deltas = np.diff(closes[-(period + 20):])
    gains = np.clip(deltas, 0, None)
    losses = np.clip(-deltas, 0, None)
    # Wilder smoothing
    ag, al = gains[:period].mean(), losses[:period].mean()
    for i in range(period, len(gains)):
        ag = (ag * (period - 1) + gains[i]) / period
        al = (al * (period - 1) + losses[i]) / period
    if al == 0:
        return 100.0
    rs = ag / al
    return 100 - 100 / (1 + rs)

def bollinger_stats(closes, period=20, mult=2.0):
    seg = closes[-period:]
    mid = seg.mean()
    sd = seg.std()
    return mid, mid + mult * sd, mid - mult * sd

def atr(candles, period=14):
    trs = []
    for i in range(max(1, len(candles) - period), len(candles)):
        c, p = candles[i], candles[i - 1]
        trs.append(max(c["high"] - c["low"],
                       abs(c["high"] - p["close"]),
                       abs(c["low"] - p["close"])))
    return float(np.mean(trs)) if trs else 0.0

def vwap(candles):
    tp = np.array([(c["high"] + c["low"] + c["close"]) / 3 for c in candles])
    v  = np.array([c["volume"] for c in candles])
    return float((tp * v).sum() / v.sum()) if v.sum() > 0 else tp.mean()

def candle_patterns(candles):
    """Simple pattern votes on fully CLOSED candles adjacent to the last closed one."""
    votes = []
    if len(candles) < 3:
        return votes
    c1, c0 = candles[-3], candles[-2]      # last two CLOSED candles
    def body(c):  return abs(c["close"] - c["open"])
    def rng(c):   return max(c["high"] - c["low"], 1e-9)
    def green(c): return c["close"] > c["open"]

    # Engulfing
    if green(c1) is False and green(c0) and c0["close"] > c1["open"] and c0["open"] < c1["close"]:
        votes.append(("Bullish Engulfing", 1.0))
    if green(c1) is True and not green(c0) and c0["close"] < c1["open"] and c0["open"] > c1["close"]:
        votes.append(("Bearish Engulfing", -1.0))
    # Hammer / Shooting star on the last closed candle
    b, r = body(c0), rng(c0)
    lower = min(c0["open"], c0["close"]) - c0["low"]
    upper = c0["high"] - max(c0["open"], c0["close"])
    if b < 0.35 * r and lower > 2 * b:
        votes.append(("Hammer", 0.8))
    if b < 0.35 * r and upper > 2 * b:
        votes.append(("Shooting Star", -0.8))
    if b < 0.08 * r:
        votes.append(("Doji (indecision)", 0.0))
    return votes

def support_resistance(candles, lookback=40, k=2):
    piv_hi, piv_lo = [], []
    seg = candles[-lookback:]
    for i in range(k, len(seg) - k):
        hi = seg[i]["high"]; lo = seg[i]["low"]
        if all(hi >= seg[j]["high"] for j in (i - 1, i, i + 1)):
            piv_hi.append(hi)
        if all(lo <= seg[j]["low"] for j in (i - 1, i + 1)):
            piv_lo.append(lo)
    return piv_hi, piv_lo

# --------------------------- signal aggregation ------------------------------ #
def analyze(candles, live_price, remaining_s, window_start_price):
    """
    Returns a snapshot dict: indicator values, per-indicator votes,
    weighted score, probabilities, confidence, decision.
    All inputs are from data available at the instant of the call.
    """
    votes = []          # list of (name, vote in [-1,1], weight, detail)
    vals = {}           # human-readable values for the dashboard

    closes = np.array([c["close"] for c in candles], dtype=float)
    price = live_price

    # ---- RSI(14)
    _rsi = rsi(closes, 14)
    vals["RSI(14)"] = f"{_rsi:.1f}"
    v = 0.0
    if _rsi < 30:        v = +1.0
    elif _rsi > 70:      v = -1.0
    elif _rsi > 55:      v = +0.4
    elif _rsi < 45:      v = -0.4
    votes.append(("RSI(14)", v, WEIGHTS["RSI(14)"],
                 "overbought" if _rsi > 70 else "oversold" if _rsi < 30 else "neutral"))

    # ---- MACD(12,26,9)
    ema12, ema26 = ema(closes, 12), ema(closes, 26)
    macd_line = ema12 - ema26
    signal = ema(macd_line, 9)
    hist = macd_line - signal
    vals["MACD hist"] = f"{hist[-1]:.2f}"
    v = 0.0
    if hist[-1] > 0 and hist[-1] > hist[-2]:  v = +1.0
    elif hist[-1] < 0 and hist[-1] < hist[-2]: v = -1.0
    elif hist[-1] > 0:                        v = +0.4
    elif hist[-1] < 0:                        v = -0.4
    votes.append(("MACD", v, WEIGHTS["MACD"], "hist slope"))

    # ---- EMA 9 / 21 cross + price vs EMA9
    ema9, ema21 = ema(closes, 9), ema(closes, 21)
    vals["EMA 9/21"] = f"{ema9[-1]:.1f} / {ema21[-1]:.1f}"
    v = 0.5 * (1 if ema9[-1] > ema21[-1] else -1) + \
        0.5 * (1 if price > ema9[-1] else -1)
    votes.append(("EMA 9/21", v, WEIGHTS["EMA 9/21"], "cross+position"))

    # ---- SMA 50
    sma50 = closes[-50:].mean() if len(closes) >= 50 else closes.mean()
    vals["SMA 50"] = f"{sma50:.1f}"
    v = 0.0
    if price > sma50 * 1.0015: v = +0.6
    elif price < sma50 * 0.9985: v = -0.6
    votes.append(("SMA 50", v, WEIGHTS["SMA 50"], "price vs SMA"))

    # ---- Bollinger %B
    mid, up, lo = bollinger_stats(closes)
    width = up - mid
    pctb = (price - lo) / (up - lo) if width > 0 else 0.5
    vals["Bollinger %B"] = f"{pctb:.2f}"
    v = 0.0
    if pctb < 0.10:   v = +0.9        # tag lower band -> snap-back potential
    elif pctb > 0.90: v = -0.9
    elif pctb > 0.55:  v = +0.3
    elif pctb < 0.45:  v = -0.3
    votes.append(("Bollinger", v, WEIGHTS["Bollinger"], "%B"))

    # ---- VWAP
    w = vwap(candles)
    vals["VWAP"] = f"{w:.1f}"
    off = (price - w) / w
    v = np.clip(off * 400, -1, 1)     # scale: 0.25% above VWAP -> full vote
    votes.append(("VWAP", v, WEIGHTS["VWAP"], f"{off*100:+.3f}%"))

    # ---- Volume confirmation (closed candles only)
    closed = [c for c in candles if c["closed"]]
    if len(closed) >= 22:
        lastc = closed[-1]
        avgvol = np.mean([c["volume"] for c in closed[-21:-1]])
        hi_vol = lastc["volume"] > 1.5 * avgvol
        rd = 1 if lastc["close"] > lastc["open"] else -1
        v = rd * 0.8 if hi_vol else 0.0
        votes.append(("Volume", v, WEIGHTS["Volume"],
                      "high+directional" if hi_vol else "normal"))
        vals["Volume"] = f"{lastc['volume']:.0f} ({'HIGH' if hi_vol else 'avg'})"
    else:
        votes.append(("Volume", 0, WEIGHTS["Volume"], "n/a"))

    # ---- Candlestick patterns (avg of pattern votes)
    pats = candle_patterns(closed)
    vals["Patterns"] = ", ".join(p[0] for p in pats) or "none"
    pv = [p[1] for p in pats if p[1] != 0]
    v = float(np.mean(pv)) if pv else 0.0
    votes.append(("Candle Pattern", v, WEIGHTS["Candle Pattern"],
                 vals["Patterns"]))

    # ---- Support / Resistance
    piv_hi, piv_lo = support_resistance(closed)
    _atr = atr(closed, 14)
    v = 0.0; detail = "mid-range"
    nbr = [h for h in piv_hi if h > price]
    nbs = [l for l in piv_lo if l < price]
    res = min(nbr) - price if nbr else float("inf")   # distance to resistance
    sup = price - max(nbs) if nbs else float("inf")   # distance to support
    if sup < 0.6 * _atr and price > closed[-1]["open"]:
        v = +0.8; detail = f"bouncing off support ${max(nbs):,.0f}"
    elif res < 0.6 * _atr and price < closed[-1]["open"]:
        v = -0.8; detail = f"rejected at resistance ${min(nbr):,.0f}"
    elif sup < res:
        v = +0.25; detail = "above mid-range (support closer)"
    elif res < sup:
        v = -0.25; detail = "below mid-range (resistance closer)"
    votes.append(("Support/Resist", v, WEIGHTS["Support/Resist"], detail))

    # ---- Momentum ROC-3 (3 closed candles)
    if len(closed) >= 4:
        roc = (price - closed[-4]["close"]) / closed[-4]["close"]
        vals["ROC-3"] = f"{roc*100:+.3f}%"
        v = np.clip(roc * 300, -1, 1)   # 0.33% move -> full vote
    else:
        v = 0.0; vals["ROC-3"] = "n/a"
    votes.append(("Momentum ROC-3", v, WEIGHTS["Momentum ROC-3"], "3m rate of change"))

    # ---- Volatility (confidence modifier, not directional)
    atrp = _atr / price * 100
    atr_hist = atr(closed[-60:], 14) if len(closed) > 60 else _atr
    vol_amp = _atr / atr_hist if atr_hist > 0 else 1.0
    vals["ATR% (vol)"] = f"{atrp:.4f}%  (amp x{vol_amp:.2f})"

    # ---------------- aggregate ---------------- #
    total_w = sum(WEIGHTS.values())
    score = sum(v_ * w for _, v_, w, _ in votes) / total_w   # in [-1, 1]

    dir_w = sum(w for _, v_, w, _ in votes if v_ != 0)
    if dir_w > 0:
        agree_w = sum(w for _, v_, w, _ in votes
                     if v_ != 0 and np.sign(v_) == np.sign(score))
        agreement = agree_w / dir_w
    else:
        agreement = 0.0

    prob_up = 1.0 / (1.0 + math.exp(-3.2 * score))
    prob_up = min(max(prob_up, 0.05), 0.95)

    clear = abs(score) >= NO_SIGNAL_THRESHOLD
    if clear and vol_amp > 2.0 and abs(score) < 0.25:
        clear = False   # extreme volatility + weak signal -> stand aside

    if clear:
        decision = "UP" if score > 0 else "DOWN"
        confidence = int(np.clip(
            100 * min(1.0, abs(score) * (0.7 + 0.6 * agreement)), 10, 95))
    else:
        decision, confidence = "NO CLEAR SIGNAL", 0

    delta_now = price - window_start_price
    return {
        "votes": votes, "vals": vals, "score": round(score, 4),
        "agreement": round(agreement, 3), "prob_up": prob_up,
        "prob_down": 1 - prob_up, "confidence": confidence,
        "decision": decision, "price": price,
        "delta": delta_now, "delta_pct": 100 * delta_now / window_start_price,
        "remaining": int(remaining_s), "atr_pct": atrp, "vol_amp": vol_amp,
    }

# --------------------------------------------------------------------------- #
# Chart rendering — Polymarket-style dark theme
# --------------------------------------------------------------------------- #
UP_C, DOWN_C, BG, GRID = "#16C784", "#EA3943", "#0E1117", "#232A36"

def render_chart(candles, window_start, start_price, snap):
    show = candles[-35:]                       # ~30 min of context
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=110)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)

    # highlight the live market window (Polymarket shows the active 5m chart)
    xs, xw = [], 0.5
    for i, c in enumerate(show):
        color = UP_C if c["close"] >= c["open"] else DOWN_C
        ax.vlines(i, c["low"], c["high"], color=color, linewidth=1)
        b_lo, b_hi = sorted((c["open"], c["close"]))
        ax.add_patch(Rectangle((i - 0.32, b_lo), 0.64, max(b_hi - b_lo, 1e-6),
                               facecolor=color, edgecolor=color))
        xs.append(datetime.fromtimestamp(c["open_time"] / 1000, timezone.utc))

    # market-open reference line (Polymarket's horizontal "start price" line)
    ax.axhline(start_price, color="#FFFFFF", linewidth=1.4, linestyle="--",
               alpha=0.9, label=f"Market Open  ${start_price:,.0f}")

    # shade the active window
    idx_ws = len(show) - sum(1 for c in show if c["open_time"] < window_start * 1000)
    if 0 <= idx_ws < len(show):
        ax.axvspan(idx_ws - 0.5, len(show) - 0.5 + 0.5, color="#FFFFFF", alpha=0.04)

    ticks = list(range(0, len(show), 5))
    ax.set_xticks(ticks)
    ax.set_xticklabels([xs[t].strftime("%H:%M") for t in ticks], color="#8B98A9")
    for y in ax.get_yticklabels(): y.set_color("#8B98A9")
    ax.grid(color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)

    title = (f"BTC/USD · 5-Min Market · "
             f"Now ${snap['price']:,.1f} ({snap['delta_pct']:+.3f}%)  |  "
             f"AI: {snap['decision']}")
    ax.set_title(title, color="white", fontsize=12, pad=12, loc="left")
    ax.legend(facecolor=BG, labelcolor="white", edgecolor=GRID, loc="upper left")
    fig.tight_layout()
    fig.savefig(CHART_PATH, facecolor=BG)
    plt.close(fig)

# --------------------------------------------------------------------------- #
# Dashboard message
# --------------------------------------------------------------------------- #
def arrow(v):
    return "🟢 ▲" if v > 0.15 else "🔴 ▼" if v < -0.15 else "⚪ —"

def build_dashboard(snap, window_start, start_price):
    end = window_start + WINDOW_SEC
    pred_t = datetime.fromtimestamp(window_start, timezone.utc).strftime("%H:%M")
    lines = [
        "🎛 <b>BTC 5-MIN UP/DOWN · MARKET DASHBOARD</b>",
        f".UTC window <b>{pred_t} → {datetime.fromtimestamp(end, timezone.utc).strftime('%H:%M')}</b>",
        "",
        f"💵 Current price:  <b>${snap['price']:,.1f}</b>",
        f"📌 Market start:   <b>${start_price:,.1f}</b>",
        (f"↕ Difference:      <b>{snap['delta']:+,.1f}</b> "
         f"({snap['delta_pct']:+.3f}%)"),
        f"⏱ Remaining at prediction: <b>{snap['remaining']}s</b>",
        "",
        "<b>─ Indicators ─</b>",
    ]
    for name, v, w, detail in snap["votes"]:
        lines.append(f"{arrow(v)} {name:<15} <code>{snap['vals'].get(name, '')}</code>"
                     f"  <i>({detail})</i>")
    lines += [
        f"📈 Volatility: ATR {snap['atr_pct']:.4f}% (amp ×{snap['vol_amp']:.2f})",
        "",
        "<b>─ AI Signal ─</b>",
    ]
    if snap["decision"] == "NO CLEAR SIGNAL":
        lines.append("⚪ <b>NO CLEAR SIGNAL</b> — indicators mixed; standing aside.")
    else:
        lines.append(
            f"{'🟢 UP' if snap['decision'] == 'UP' else '🔴 DOWN'}"
            f"  P(UP) {snap['prob_up']*100:.1f}% · P(DOWN) {snap['prob_down']*100:.1f}%"
            f" · Confidence {snap['confidence']}%"
            f"\nWeighted score {snap['score']:+.3f} · agreement {snap['agreement']*100:.0f}%")
    lines.append("\n<i>Data: Binance BTCUSDT spot · no lookahead · "
                 "not financial advice</i>")
    return "\n".join(lines)

# --------------------------------------------------------------------------- #
# Prediction / settlement engine
# --------------------------------------------------------------------------- #
state_seen = set()   # window_starts already handled this run

async def make_prediction(app, window_start, mode="scheduled"):
    window_end = window_start + WINDOW_SEC
    market_id = f"{window_start}" if mode == "scheduled" else \
                f"{window_start}-manual-{int(time.time())}"
    now = time.time()
    remaining = window_end - now

    async with aiohttp.ClientSession() as session:
        live = await fetch_live_price(session)
        candles = await fetch_klines(session)
        start_price = await price_at_window_boundary(session, window_start)
        if start_price is None:  # fallback: previous closed candle's close
            cands = [c for c in candles if c["open_time"] <= window_start * 1000]
            start_price = cands[-1]["close"] if cands else live
        rebuild_forming_candle(candles, live)

    snap = analyze(candles, live, remaining, start_price)

    db_exec("""INSERT OR IGNORE INTO predictions
        (market_id, window_start, window_end, mode, start_price, predict_ts,
         price_at_pred, decision, prob_up, prob_down, confidence, score,
         indicator_votes, settled, created_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,0,?)""",
        (market_id, window_start, window_end, mode, start_price, now,
         live, snap["decision"], snap["prob_up"], snap["prob_down"],
         snap["confidence"], snap["score"],
         json.dumps({n: v for n, v, _, _ in snap["votes"]}), now))

    render_chart(candles, window_start, start_price, snap)
    text = build_dashboard(snap, window_start, start_price)
    for chat_id in get_subscribers():
        try:
            with open(CHART_PATH, "rb") as f:
                await app.bot.send_photo(chat_id, f,
                    caption=(f"🤖 Prediction for market "
                             f"{datetime.fromtimestamp(window_start, timezone.utc).strftime('%H:%M')} UTC"
                             f"  →  <b>{snap['decision']}</b>"),
                    parse_mode=ParseMode.HTML)
            await app.bot.send_message(chat_id, text, parse_mode=ParseMode.HTML)
        except Exception as e:
            log.warning("send to %s failed: %s", chat_id, e)
    log.info("PREDICTION %s window=%s decision=%s", mode, window_start, snap["decision"])
    return snap

async def settle_due(app, now):
    rows = db_exec(
        "SELECT market_id, window_start, window_end, start_price, decision, mode "
        "FROM predictions WHERE settled=0 AND window_end <= ? "
        "AND decision != 'NO CLEAR SIGNAL'", (now - 4,), fetch=True)
    for market_id, ws, we, sp, decision, mode in rows:
        async with aiohttp.ClientSession() as session:
            close_price = await price_at_window_boundary(session, we)
        if close_price is None:
            db_exec("UPDATE predictions SET settled=0 WHERE market_id=?", (market_id,))
            continue
        outcome = "UP" if close_price > sp else "DOWN"   # ties count as DOWN
        correct = (decision == outcome)
        db_exec("""UPDATE predictions SET close_price=?, outcome=?, settled=1,
                   WHERE market_id=?""".replace(",\n ", "\n "),
                (close_price, outcome, market_id))
        db_exec("UPDATE predictions SET close_price=?, outcome=?, settled=1 "
                "WHERE market_id=?", (close_price, outcome, market_id))
        st = stats_summary(scheduled_only=True)
        for chat_id in get_subscribers():
            try:
                await app.bot.send_message(
                    chat_id,
                    f"🏁 <b>MARKET SETTLED</b> {datetime.fromtimestamp(ws, timezone.utc).strftime('%H:%M')} UTC\n"
                    f"Open <b>${sp:,.1f}</b> → Close <b>${close_price:,.1f}</b> = <b>{outcome}</b>\n"
                    f"Prediction: <b>{decision}</b> → "
                    f"{'✅ CORRECT' if correct else '❌ WRONG'}\n\n{st}",
                    parse_mode=ParseMode.HTML)
            except Exception:
                pass

async def market_supervisor(app: Application):
    while True:
        try:
            now = time.time()
            ws = int(now) // WINDOW_SEC * WINDOW_SEC
            we = ws + WINDOW_SEC
            remaining = we - now
            if ws not in state_seen:
                if PRED_LOW_S <= remaining <= PRED_HIGH_S:
                    state_seen.add(ws)
                    await make_prediction(app, ws, mode="scheduled")
                elif remaining < PRED_LOW_S:
                    # missed the 3:00-3:30-before-close window -> skip market
                    state_seen.add(ws)
                    log.info("window %s skipped (late start)", ws)
            await settle_due(app, now)
        except Exception:
            log.exception("supervisor error")
        await asyncio.sleep(1)

# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def stats_summary(scheduled_only=True):
    q = "SELECT decision, outcome, indicator_votes FROM predictions " \
        "WHERE settled=1 AND decision IN ('UP','DOWN')"
    if scheduled_only:
        q += " AND mode='scheduled'"
    rows = db_exec(q, fetch=True)
    if not rows:
        return "📊 No settled predictions yet."
    total = len(rows)
    correct = sum(1 for d, o, _ in rows if d == o)
    ups    = [(d, o, iv) for d, o, iv in rows if o == "UP"]
    downs  = [(d, o, iv) for d, o, iv in rows if o == "DOWN"]
    up_acc  = sum(1 for d, o, _ in ups   if d == "UP") / len(ups) if ups else None
    down_acc = sum(1 for d, o, _ in downs if d == "DOWN") / len(downs) if downs else None
    txt = (f"📊 <b>ACCURACY</b> — settled markets: <b>{total}</b>\n"
           f"Overall: <b>{100*correct/total:.1f}%</b> ({correct}/{total}) correct\n")
    if up_acc is not None:
        txt += f"UP outcome accuracy:   <b>{100*up_acc:.1f}%</b> ({len(ups)} UP markets)\n"
    if down_acc is not None:
        txt += f"DOWN outcome accuracy: <b>{100*down_acc:.1f}%</b> ({len(downs)} DOWN markets)\n"
    return txt

def indicator_reliability():
    rows = db_exec("SELECT decision, outcome, indicator_votes FROM predictions "
                   "WHERE settled=1 AND decision IN ('UP','DOWN')", fetch=True)
    agg = {}
    for d, o, iv in rows:
        votes = json.loads(iv or "{}")
        for name, vote in votes.items():
            if vote == 0:
                continue
            s = agg.setdefault(name, {"n": 0, "hit": 0})
            s["n"] += 1
            s["hit"] += 1 if (vote > 0) == (o == "UP") else 0
    if not agg:
        return "🔬 No per-indicator data yet."
    lines = ["🔬 <b>INDICATOR RELIABILITY</b> (vote vs actual outcome)"]
    for name, s in sorted(agg.items(), key=lambda kv: -kv[1]["hit"]/kv[1]["n"]):
        lines.append(f"• {name:<16} {100*s['hit']/s['n']:.0f}% "
                     f"<i>({s['hit']}/{s['n']})</i>")
    return "\n".join(lines)

# --------------------------------------------------------------------------- #
# Telegram handlers
# --------------------------------------------------------------------------- #
HELP = ("/start – subscribe to auto predictions\n"
        "/dashboard – current market status\n"
        "/predict – manual analysis now (marked manual, counted separately)\n"
        "/stats – accuracy (scheduled predictions)\n"
        "/indicators – per-indicator reliability\n"
        "/stop – unsubscribe")

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    db_exec("INSERT OR IGNORE INTO subscribers VALUES (?)", (update.effective_chat.id,))
    await update.message.reply_text(
        "🤖 <b>BTC 5-Min Up/Down Prediction AI</b> subscribed.\n"
        "You'll get a full dashboard each market when 90–120s remain.\n\n" + HELP,
        parse_mode=ParseMode.HTML)

async def cmd_stop(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    db_exec("DELETE FROM subscribers WHERE chat_id=?", (update.effective_chat.id,))
    await update.message.reply_text("🔕 Unsubscribed.")

async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(HELP)

async def cmd_dashboard(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    now = time.time()
    ws = int(now) // WINDOW_SEC * WINDOW_SEC
    we = ws + WINDOW_SEC
    async with aiohttp.ClientSession() as session:
        try:
            candles = await fetch_klines(session)
            sp = await price_at_window_boundary(session, ws)
            live = await fetch_live_price(session)
        except Exception as exc:
            log.warning("dashboard market-data error: %s", exc)
            await update.message.reply_text("⚠️ Live BTC price is temporarily unavailable. Please try again shortly.")
            return
    if sp is None:
        await update.message.reply_text("⚠️ Market start price is unavailable. Please try again shortly.")
        return
    snap = analyze(candles, live, we - now, sp)
    txt = build_dashboard(snap, ws, sp)
    try:
        with open(CHART_PATH, "rb") as f:
            await update.message.reply_photo(f, caption=txt[:1024],
                                             parse_mode=ParseMode.HTML)
    except Exception:
        await update.message.reply_text(txt, parse_mode=ParseMode.HTML)

async def cmd_predict(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    now = time.time()
    ws = int(now) // WINDOW_SEC * WINDOW_SEC
    await update.message.reply_text("⏳ Running analysis on live data…")
    snap = await make_prediction(ctx.application, ws, mode="manual")
    await update.message.reply_text(
        f"(manual) decision: <b>{snap['decision']}</b>",
        parse_mode=ParseMode.HTML)

async def cmd_stats(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(stats_summary(), parse_mode=ParseMode.HTML)

async def cmd_indicators(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(indicator_reliability(),
                                    parse_mode=ParseMode.HTML)

async def post_init(app: Application):
    await app.bot.set_my_commands([
        BotCommand("start", "Subscribe to predictions"),
        BotCommand("dashboard", "Current market dashboard"),
        BotCommand("predict", "Manual analysis now"),
        BotCommand("stats", "Prediction accuracy"),
        BotCommand("indicators", "Indicator reliability"),
        BotCommand("stop", "Unsubscribe"),
    ])
    app.create_task(price_poller())
    app.create_task(market_supervisor(app))
    log.info("Bot initialized; supervisor + price poller running.")

def main():
    if not BOT_TOKEN:
        raise SystemExit("Set the BOT_TOKEN environment variable before starting the bot.")
    app = Application.builder().token(BOT_TOKEN).post_init(post_init).build()
    app.add_handler(CommandHandler(["start", "help"], lambda u, c:
        cmd_start(u, c) if u.message.text.startswith("/start") else cmd_help(u, c)))
    app.add_handler(CommandHandler("stop", cmd_stop))
    app.add_handler(CommandHandler("dashboard", cmd_dashboard))
    app.add_handler(CommandHandler("predict", cmd_predict))
    app.add_handler(CommandHandler("stats", cmd_stats))
    app.add_handler(CommandHandler("indicators", cmd_indicators))
    app.run_polling()

if __name__ == "__main__":
    main()
