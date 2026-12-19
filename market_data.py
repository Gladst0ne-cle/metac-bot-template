"""Zero-cost, point-in-time-safe quantitative market data and empirical horizon quantiles."""

from __future__ import annotations

import logging
import math
import re
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any

import numpy as np
import requests

logger = logging.getLogger(__name__)

Bar = tuple[str, float, float, float, float]  # (YYYY-MM-DD, open, high, low, close)

_YAHOO_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
_YAHOO_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
    "Connection": "close",
}
_PUBLIC_HEADERS = {
    "User-Agent": "MetaculusResearchBot/1.0 (+https://www.metaculus.com)",
    "Connection": "close",
}

_YAHOO_QUOTE_RE = re.compile(
    r"finance\.yahoo\.com/quote/([^/?#\s\)\]>\"']+)", re.IGNORECASE
)
_COINBASE_SLASH_RE = re.compile(
    r"Coinbase\s+([A-Z0-9]{2,10})\s*/\s*USD\b", re.IGNORECASE
)
_PAIR_USD_RE = re.compile(r"\b([A-Z0-9]{2,10})[-/]USD\b")

_KEYWORD_TICKERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bVIX\b|CBOE Volatility Index", re.I), "^VIX"),
    (
        re.compile(
            r"\bUST 10Y\b|10-Year Constant Maturity|10-year Treasury|\bDGS10\b", re.I
        ),
        "^TNX",
    ),
    (re.compile(r"Nasdaq-100 Futures", re.I), "NQ=F"),
    (re.compile(r"Nasdaq-100", re.I), "^NDX"),
    (re.compile(r"S&P 500 Futures", re.I), "ES=F"),
    (re.compile(r"S&P 500", re.I), "^GSPC"),
    (re.compile(r"Gold Futures", re.I), "GC=F"),
    (re.compile(r"Crude Oil Futures|\bWTI\b", re.I), "CL=F"),
    (re.compile(r"\bNvidia\b|\bNVDA\b", re.I), "NVDA"),
    (re.compile(r"\bMicrosoft\b|\bMSFT\b", re.I), "MSFT"),
    (re.compile(r"\bApple\b|\bAAPL\b", re.I), "AAPL"),
    (re.compile(r"\bBitcoin\b|\bBTC\b", re.I), "BTC-USD"),
    (re.compile(r"\bEthereum\b|\bETH\b", re.I), "ETH-USD"),
)

_SPREAD_RE = re.compile(
    r"\b(exceed|outperform|difference between|spread|relative return)\b", re.I
)
_INTRADAY_MAX_RE = re.compile(
    r"maximum intraday|highest intraday|intraday high|\bpeak\b", re.I
)
_BIWEEKLY_RE = re.compile(
    r"\bbiweekly\b|\(\s*[A-Z][a-z]{2}\s+\d{1,2}\s*[-–]\s*[A-Z][a-z]{2}\s+\d{1,2}",
    re.I,
)
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_TEXT_DATE_RE = re.compile(
    r"\b("
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r"\s+\d{1,2},\s+20\d{2})\b"
)
_ADDITIVE_LEVEL_TICKERS = frozenset({"^VIX", "^TNX"})
_PERCENTILES = [10, 20, 40, 60, 80, 90]

_EXCHANGE_SUFFIXES: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\bNSE\b", re.I), (".NS",)),
    (re.compile(r"\bBSE\b", re.I), (".BO",)),
    (re.compile(r"\bKRX\b|\bKOSPI\b|\bKOSDAQ\b", re.I), (".KS", ".KQ")),
    (re.compile(r"\bTSE\b|\bTokyo\b", re.I), (".T",)),
    (re.compile(r"\bLSE\b|\bLondon\b", re.I), (".L",)),
    (re.compile(r"\bHKEX\b|\bHong Kong\b", re.I), (".HK",)),
    (re.compile(r"\bTSX\b", re.I), (".TO",)),
)
_EQUITY_HINT_WORDS_RE = re.compile(
    r"\b(?:share|shares|stock|closing price|close above|close below|ETF|NYSE|NASDAQ|NSE|BSE)\b",
    re.I,
)
_PAREN_TICKER_RE = re.compile(r"\(([A-Z]{2,6}(?:\.[A-Z]{1,3})?)\)")
_EQUITY_CLOSE_RE = re.compile(
    r"Will\s+([A-Z][A-Za-z0-9&.\-\s]{2,45}?)\s+(?:stock\s+|shares?\s+)?close\s+(?:above|below)\b"
)
_EQUITY_PRICE_RE = re.compile(
    r"What will\s+([A-Z][A-Za-z0-9&.\-\s]{2,45}?)(?:'s)?\s+(?:closing|stock|share)\s+price\b"
)
_PRICE_THRESHOLD_RE = re.compile(
    r"\b(?:close|finish|end|trade|be)\s+(above|below|over|under)\s+"
    r"(?:[₹$€£¥]|USD|INR|EUR|GBP|JPY)?\s*([\d,]+(?:\.\d+)?)",
    re.I,
)
_EARNINGS_RE = re.compile(
    r"\b(?:EPS|earnings per share|diluted earnings|operating income|free cash flow|"
    r"quarterly revenue|GAAP|non-GAAP|earnings report|fiscal Q[1-4]|Q[1-4]\s+FY\d{2,4})\b",
    re.I,
)
_EARNINGS_COMPANY_RE = re.compile(
    r"What will\s+([A-Z][A-Za-z0-9&.\-\s]{1,40}?)(?:'s|’s)?\s+"
    r"(?:report|GAAP|non-GAAP|diluted|quarterly|fiscal|operating|free cash flow|revenue|EPS)\b"
)
_US_TICKER_RE = re.compile(r"^[A-Z]{1,5}$")
_NASDAQ_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
    "Connection": "close",
}


def _append_unique(dst: list[str], ticker: str) -> None:
    if ticker and ticker not in dst:
        dst.append(ticker)


def extract_market_tickers(
    question_text: str,
    resolution_criteria: str = "",
    fine_print: str = "",
) -> list[str]:
    """Extract up to 2 Yahoo/Coinbase market tickers from financial or crypto questions."""
    combined = f"{question_text}\n{resolution_criteria}\n{fine_print}"
    tickers: list[str] = []

    for raw in _YAHOO_QUOTE_RE.findall(combined):
        sym = urllib.parse.unquote(raw).strip().upper()
        if sym:
            _append_unique(tickers, sym)
        if len(tickers) >= 2:
            return tickers

    for raw in _COINBASE_SLASH_RE.findall(combined):
        sym = raw.strip().upper()
        if sym not in ("US", "USD"):
            _append_unique(tickers, f"{sym}-USD")
        if len(tickers) >= 2:
            return tickers

    for raw in _PAIR_USD_RE.findall(combined):
        sym = raw.strip().upper()
        if sym not in ("US", "USD"):
            _append_unique(tickers, f"{sym}-USD")
        if len(tickers) >= 2:
            return tickers

    search_text = f"{question_text}\n{resolution_criteria}"
    hits: list[tuple[int, str]] = []
    for pattern, ticker in _KEYWORD_TICKERS:
        if ticker in tickers:
            continue
        if ticker == "^NDX" and "NQ=F" in tickers:
            continue
        if ticker == "^GSPC" and "ES=F" in tickers:
            continue
        m = pattern.search(search_text)
        if m:
            hits.append((m.start(), ticker))

    hits.sort(key=lambda item: item[0])
    for _, ticker in hits:
        if ticker == "^NDX" and "NQ=F" in tickers:
            continue
        if ticker == "^GSPC" and "ES=F" in tickers:
            continue
        _append_unique(tickers, ticker)
        if len(tickers) >= 2:
            break

    return tickers


def _parse_date_candidate(text: str) -> datetime | None:
    m_iso = _ISO_DATE_RE.search(text)
    if m_iso:
        try:
            return datetime.strptime(m_iso.group(1), "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            pass
    m_txt = _TEXT_DATE_RE.search(text)
    if m_txt:
        raw = m_txt.group(1)
        for fmt in ("%B %d, %Y", "%b %d, %Y"):
            try:
                return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def infer_horizon_trading_days(
    question_text: str,
    resolution_criteria: str = "",
    as_of_date: str | None = None,
    is_crypto: bool = False,
) -> int:
    """Infer forecast horizon in bars (trading days for TradFi, calendar days for crypto)."""
    combined = f"{question_text}\n{resolution_criteria}"
    if _BIWEEKLY_RE.search(combined):
        return 14 if is_crypto else 10

    target_dt = _parse_date_candidate(question_text)
    if target_dt is not None:
        if as_of_date:
            try:
                ref_dt = datetime.strptime(as_of_date, "%Y-%m-%d").replace(
                    tzinfo=timezone.utc
                )
            except ValueError:
                ref_dt = datetime.now(timezone.utc)
        else:
            ref_dt = datetime.now(timezone.utc)
        cal_days = max(1, (target_dt.date() - ref_dt.date()).days)
        bars = cal_days if is_crypto else round(cal_days * 5.0 / 7.0)
        return max(3, min(60, bars))

    return 10


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def fetch_yahoo_daily_bars(
    symbol: str,
    range_str: str = "1y",
    as_of_date: str | None = None,
) -> list[Bar]:
    """Fetch daily OHLC bars from Yahoo Finance v8 chart API with strict <= as_of_date filtering."""
    encoded = urllib.parse.quote(symbol, safe="")
    for attempt in range(2):
        host = _YAHOO_HOSTS[attempt % len(_YAHOO_HOSTS)]
        url = f"https://{host}/v8/finance/chart/{encoded}"
        try:
            resp = requests.get(
                url,
                params={"range": range_str, "interval": "1d"},
                headers=_YAHOO_HEADERS,
                timeout=10,
            )
            resp.raise_for_status()
            payload = resp.json()
            results = (payload.get("chart") or {}).get("result") or []
            if not results:
                return []
            res0 = results[0]
            timestamps = res0.get("timestamp") or []
            quotes = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
            opens = quotes.get("open") or []
            highs = quotes.get("high") or []
            lows = quotes.get("low") or []
            closes = quotes.get("close") or []

            by_date: dict[str, Bar] = {}
            for idx, ts in enumerate(timestamps):
                if ts is None or idx >= len(closes):
                    continue
                c = _clean_float(closes[idx])
                if c is None:
                    continue
                d_str = datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime(
                    "%Y-%m-%d"
                )
                if as_of_date and d_str > as_of_date:
                    continue
                o = _clean_float(opens[idx]) if idx < len(opens) else None
                h = _clean_float(highs[idx]) if idx < len(highs) else None
                l = _clean_float(lows[idx]) if idx < len(lows) else None
                by_date[d_str] = (
                    d_str,
                    o if o is not None else c,
                    h if h is not None else c,
                    l if l is not None else c,
                    c,
                )
            return [by_date[d] for d in sorted(by_date)]
        except Exception as exc:
            logger.debug(f"Yahoo fetch failed ({symbol}, attempt={attempt + 1}): {exc}")
            if attempt == 0:
                time.sleep(0.8)
    return []


def fetch_coinbase_daily_bars(
    pair: str,
    as_of_date: str | None = None,
) -> list[Bar]:
    """Fetch crypto daily bars from Coinbase Exchange API, Yahoo fallback, or live spot price."""
    norm_pair = pair.strip().upper()
    url = f"https://api.exchange.coinbase.com/products/{urllib.parse.quote(norm_pair)}/candles"
    for attempt in range(2):
        try:
            resp = requests.get(
                url,
                params={"granularity": 86400},
                headers=_PUBLIC_HEADERS,
                timeout=10,
            )
            resp.raise_for_status()
            rows = resp.json()
            if isinstance(rows, list) and rows:
                by_date: dict[str, Bar] = {}
                for row in rows:
                    if not isinstance(row, list) or len(row) < 5:
                        continue
                    ts, low_v, high_v, open_v, close_v = row[:5]
                    c = _clean_float(close_v)
                    if c is None:
                        continue
                    d_str = datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime(
                        "%Y-%m-%d"
                    )
                    if as_of_date and d_str > as_of_date:
                        continue
                    o = _clean_float(open_v)
                    h = _clean_float(high_v)
                    l = _clean_float(low_v)
                    by_date[d_str] = (
                        d_str,
                        o if o is not None else c,
                        h if h is not None else c,
                        l if l is not None else c,
                        c,
                    )
                if by_date:
                    return [by_date[d] for d in sorted(by_date)]
        except Exception as exc:
            logger.debug(
                f"Coinbase Exchange candles failed ({norm_pair}, attempt={attempt + 1}): {exc}"
            )
            if attempt == 0:
                time.sleep(0.8)

    yahoo_bars = fetch_yahoo_daily_bars(norm_pair, range_str="1y", as_of_date=as_of_date)
    if yahoo_bars:
        return yahoo_bars

    if as_of_date is None:
        try:
            spot_url = f"https://api.coinbase.com/v2/prices/{urllib.parse.quote(norm_pair)}/spot"
            resp = requests.get(spot_url, headers=_PUBLIC_HEADERS, timeout=8)
            resp.raise_for_status()
            amount = ((resp.json().get("data") or {}).get("amount"))
            spot = _clean_float(amount)
            if spot is not None and spot > 0:
                today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                return [(today, spot, spot, spot, spot)]
        except Exception as exc:
            logger.debug(f"Coinbase spot fetch failed ({norm_pair}): {exc}")

    return []


def format_fred_horizon_quantiles(
    sid: str,
    rows: list[tuple[str, float]],
    horizon_obs: int = 10,
) -> str:
    """Compute empirical rolling h-observation anchored quantiles for daily FRED series."""
    if horizon_obs < 1 or len(rows) < max(30, horizon_obs + 15):
        return ""

    tail_dates: list[datetime] = []
    for d_str, _ in rows[-10:]:
        try:
            tail_dates.append(datetime.strptime(d_str, "%Y-%m-%d"))
        except ValueError:
            return ""
    gaps = [
        (tail_dates[i] - tail_dates[i - 1]).days for i in range(1, len(tail_dates))
    ]
    if not gaps or float(np.median(gaps)) > 4.0:
        return ""

    vals = np.array([v for _, v in rows[-260:]], dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < horizon_obs + 15:
        return ""

    diffs = vals[horizon_obs:] - vals[:-horizon_obs]
    if len(diffs) < 15:
        return ""

    last_val = float(vals[-1])
    anchored = last_val + diffs
    q = np.percentile(anchored, _PERCENTILES)
    return (
        f"  Empirical {horizon_obs}-obs anchored level quantiles "
        f"(N={len(diffs)}, current={last_val:.3f}): "
        f"P10={q[0]:.3f}, P20={q[1]:.3f}, P40={q[2]:.3f}, "
        f"P60={q[3]:.3f}, P80={q[4]:.3f}, P90={q[5]:.3f}"
    )


def _format_q_line(label: str, arr: np.ndarray, unit: str = "", digits: int = 2) -> str:
    q = np.percentile(arr, _PERCENTILES)
    fmt = f".{digits}f"
    suffix = f" {unit}" if unit else ""
    return (
        f"  {label}{suffix} (N={len(arr)}): "
        f"P10={format(q[0], fmt)}, P20={format(q[1], fmt)}, P40={format(q[2], fmt)}, "
        f"P60={format(q[3], fmt)}, P80={format(q[4], fmt)}, P90={format(q[5], fmt)}"
    )


def _summarize_spread(
    sym_a: str,
    bars_a: list[Bar],
    sym_b: str,
    bars_b: list[Bar],
    horizon: int,
) -> list[str]:
    map_a = {b[0]: b[4] for b in bars_a if b[4] > 1e-12}
    map_b = {b[0]: b[4] for b in bars_b if b[4] > 1e-12}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return []
    a = np.array([map_a[d] for d in common], dtype=float)
    b = np.array([map_b[d] for d in common], dtype=float)
    lines = [
        f"- {sym_a} vs {sym_b} overlapping bars: {len(common)} "
        f"(latest {common[-1]}: {sym_a}={a[-1]:.3f}, {sym_b}={b[-1]:.3f})"
    ]
    if len(common) < max(25, horizon + 10):
        return lines

    ret_a = 100.0 * (a[horizon:] / a[:-horizon] - 1.0)
    ret_b = 100.0 * (b[horizon:] / b[:-horizon] - 1.0)
    spread = ret_a - ret_b
    spread = spread[np.isfinite(spread)]
    if len(spread) < 10:
        return lines

    lines.append(
        f"  Trailing {horizon}-bar return spread ({sym_a} - {sym_b}): "
        f"latest={spread[-1]:+.2f} pp, mean={float(np.mean(spread)):+.2f} pp, "
        f"std={float(np.std(spread)):.2f} pp"
    )
    lines.append(
        _format_q_line(
            f"Empirical rolling {horizon}-bar spread quantiles in", spread, unit="pp"
        )
    )
    if len(spread) >= 80:
        recent = spread[-60:]
        q_1y = np.percentile(spread, _PERCENTILES)
        q_60 = np.percentile(recent, _PERCENTILES)
        q_blend = 0.5 * q_1y + 0.5 * q_60
        lines.append(
            f"  Recent 60-bar spread std={float(np.std(recent)):.2f} pp; "
            f"50/50 regime-blended {horizon}-bar spread quantiles in pp: "
            f"P10={q_blend[0]:.2f}, P20={q_blend[1]:.2f}, P40={q_blend[2]:.2f}, "
            f"P60={q_blend[3]:.2f}, P80={q_blend[4]:.2f}, P90={q_blend[5]:.2f}"
        )
    return lines


def _summarize_intraday_max(sym: str, bars: list[Bar], horizon: int) -> list[str]:
    valid = [b for b in bars if b[2] > 1e-12 and b[4] > 1e-12]
    if not valid:
        return []
    last_d, _, _, _, last_c = valid[-1]
    recent_5d_hi = max(b[2] for b in valid[-5:])
    lines = [
        f"- {sym} latest ({last_d}): close={last_c:.2f}, trailing 5-bar intraday high={recent_5d_hi:.2f}"
    ]
    if len(valid) < max(25, horizon + 10):
        return lines

    highs = np.array([b[2] for b in valid], dtype=float)
    closes = np.array([b[4] for b in valid], dtype=float)
    uncond_max: list[float] = []
    scaled_max: list[float] = []
    for i in range(len(valid) - horizon + 1):
        win_hi = float(np.max(highs[i : i + horizon]))
        start_c = float(closes[i - 1]) if i > 0 else float(closes[0])
        if start_c > 1e-12 and math.isfinite(win_hi):
            uncond_max.append(win_hi)
            scaled_max.append(last_c * (win_hi / start_c))

    if len(uncond_max) < 10:
        return lines

    u_arr = np.array(uncond_max, dtype=float)
    s_arr = np.array(scaled_max, dtype=float)
    q_u = np.percentile(u_arr, _PERCENTILES)
    q_s = np.percentile(s_arr, _PERCENTILES)
    q_blend = 0.5 * q_u + 0.5 * q_s
    lines.append(_format_q_line(f"Empirical uncond {horizon}-bar intraday-max", u_arr))
    lines.append(_format_q_line(f"Empirical level-scaled {horizon}-bar intraday-max", s_arr))
    lines.append(
        f"  50/50 regime-blended {horizon}-bar intraday-max: "
        f"P10={q_blend[0]:.2f}, P20={q_blend[1]:.2f}, P40={q_blend[2]:.2f}, "
        f"P60={q_blend[3]:.2f}, P80={q_blend[4]:.2f}, P90={q_blend[5]:.2f}"
    )
    return lines


def search_yahoo_ticker(query: str, hint_text: str = "") -> str | None:
    """Resolve an equity or ETF query to a Yahoo Finance symbol using exchange hints."""
    q = (query or "").strip()[:80]
    if not q:
        return None
    for attempt in range(2):
        try:
            resp = requests.get(
                "https://query1.finance.yahoo.com/v1/finance/search",
                params={"q": q, "quotesCount": 5, "newsCount": 0},
                headers=_YAHOO_HEADERS,
                timeout=8,
            )
            resp.raise_for_status()
            quotes = resp.json().get("quotes") or []
            candidates = [
                str(item.get("symbol") or "").strip().upper()
                for item in quotes
                if item.get("quoteType")
                in ("EQUITY", "ETF", "INDEX", "FUTURE", "CRYPTOCURRENCY")
                and str(item.get("symbol") or "").strip()
            ]
            if not candidates:
                return None
            for hint_re, suffixes in _EXCHANGE_SUFFIXES:
                if hint_re.search(hint_text or ""):
                    for sym in candidates:
                        if any(sym.endswith(sfx) for sfx in suffixes):
                            return sym
            return candidates[0]
        except Exception as exc:
            logger.debug(f"Yahoo ticker search failed ({q}, attempt={attempt + 1}): {exc}")
            if attempt == 0:
                time.sleep(0.8)
    return None


def _extract_equity_query_heuristic(question_text: str) -> str:
    """Extract an equity ticker or company query only for explicit stock/price questions."""
    txt = (question_text or "").strip()
    if not txt:
        return ""
    if _EQUITY_HINT_WORDS_RE.search(txt):
        m_paren = _PAREN_TICKER_RE.search(txt)
        if m_paren and m_paren.group(1) not in ("USD", "EUR", "INR", "GBP", "JPY", "UTC"):
            return m_paren.group(1)
    m_close = _EQUITY_CLOSE_RE.search(txt)
    if m_close:
        return re.sub(r"\s+", " ", m_close.group(1)).strip()
    m_price = _EQUITY_PRICE_RE.search(txt)
    if m_price:
        return re.sub(r"\s+", " ", m_price.group(1)).strip()
    if _EARNINGS_RE.search(txt):
        m_paren = _PAREN_TICKER_RE.search(txt)
        if m_paren and m_paren.group(1) not in ("USD", "EUR", "INR", "GBP", "JPY", "UTC"):
            return m_paren.group(1)
        m_earn = _EARNINGS_COMPANY_RE.search(txt)
        if m_earn:
            return re.sub(r"\s+", " ", m_earn.group(1)).strip()
    return ""


def fetch_nasdaq_earnings_consensus(symbol: str) -> list[str]:
    """Fetch free Nasdaq/Zacks quarterly EPS consensus, range, and 4Q surprise history."""
    sym = (symbol or "").strip().upper()
    if not _US_TICKER_RE.match(sym):
        return []
    lines: list[str] = []
    try:
        r_fc = requests.get(
            f"https://api.nasdaq.com/api/analyst/{sym}/earnings-forecast",
            headers=_NASDAQ_HEADERS,
            timeout=8,
        )
        r_fc.raise_for_status()
        q_rows = (((r_fc.json().get("data") or {}).get("quarterlyForecast") or {}).get("rows")) or []
        parts: list[str] = []
        for row in q_rows[:3]:
            f_end = str(row.get("fiscalEnd") or "").strip()
            cons = row.get("consensusEPSForecast")
            lo = row.get("lowEPSForecast")
            hi = row.get("highEPSForecast")
            n_est = row.get("noOfEstimates")
            up = row.get("up")
            dn = row.get("down")
            if f_end and cons not in (None, ""):
                rng = f" [{lo}..{hi}]" if lo not in (None, "") and hi not in (None, "") else ""
                meta_bits: list[str] = []
                if n_est not in (None, ""):
                    meta_bits.append(f"n={n_est}")
                if up not in (None, "") or dn not in (None, ""):
                    meta_bits.append(f"rev +{up or 0}/-{dn or 0}")
                meta = f" ({', '.join(meta_bits)})" if meta_bits else ""
                parts.append(f"{f_end}: ${cons}{rng}{meta}")
        if parts:
            lines.append(
                f"- Wall Street EPS Consensus (Nasdaq/Zacks, {sym}): " + "; ".join(parts)
            )
    except Exception as exc:
        logger.debug(f"Nasdaq earnings forecast failed ({sym}): {exc}")

    try:
        r_sp = requests.get(
            f"https://api.nasdaq.com/api/company/{sym}/earnings-surprise",
            headers=_NASDAQ_HEADERS,
            timeout=8,
        )
        r_sp.raise_for_status()
        s_rows = (
            ((r_sp.json().get("data") or {}).get("earningsSurpriseTable") or {}).get("rows")
        ) or []
        sp_parts: list[str] = []
        for row in s_rows[:4]:
            fq = str(row.get("fiscalQtrEnd") or "").strip()
            eps = row.get("eps")
            cons = row.get("consensusForecast")
            pct = row.get("percentageSurprise")
            if fq and eps not in (None, ""):
                vs = f" vs ${cons}" if cons not in (None, "") else ""
                pct_v = _clean_float(pct)
                pct_s = f" ({pct_v:+.2f}%)" if pct_v is not None else ""
                sp_parts.append(f"{fq}: ${eps}{vs}{pct_s}")
        if sp_parts:
            lines.append(f"- Recent 4Q EPS Surprises ({sym}): " + "; ".join(sp_parts))
    except Exception as exc:
        logger.debug(f"Nasdaq earnings surprise failed ({sym}): {exc}")

    return lines


def _extract_price_threshold(question_text: str) -> tuple[str, float] | None:
    """Parse binary price threshold like 'close above ₹111' -> ('above', 111.0)."""
    m = _PRICE_THRESHOLD_RE.search(question_text or "")
    if not m:
        return None
    direction = m.group(1).lower()
    if direction == "over":
        direction = "above"
    elif direction == "under":
        direction = "below"
    try:
        val = float(m.group(2).replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    return (direction, val)


def _format_threshold_gap_line(
    last_c: float, fmt: str, direction: str, target_val: float, n_bars: int
) -> str:
    pct_move = ((target_val / last_c) - 1.0) * 100.0
    return (
        f"  Target threshold {direction} {target_val:g} vs spot {format(last_c, fmt)}: "
        f"requires {pct_move:+.1f}% move (short history N={n_bars}; no empirical quantiles)"
    )


def _summarize_single_asset(
    sym: str,
    bars: list[Bar],
    horizon: int,
    threshold: tuple[str, float] | None = None,
) -> list[str]:
    if not bars:
        return []
    last_d, _, _, _, last_c = bars[-1]
    digits = 3 if sym in _ADDITIVE_LEVEL_TICKERS else (4 if last_c < 10.0 else 2)
    fmt = f".{digits}f"

    if len(bars) == 1:
        lines = [f"- {sym} live spot snapshot ({last_d}): spot={format(last_c, fmt)}"]
        if threshold is not None and last_c > 1e-12:
            lines.append(_format_threshold_gap_line(last_c, fmt, threshold[0], threshold[1], 1))
        return lines

    closes = np.array([b[4] for b in bars], dtype=float)
    highs = np.array([b[2] for b in bars], dtype=float)
    lows = np.array([b[3] for b in bars], dtype=float)

    recent_n = min(10, len(bars))
    hi_10 = float(np.max(highs[-recent_n:]))
    lo_10 = float(np.min(lows[-recent_n:]))

    vol_parts: list[str] = []
    pos_closes = closes[closes > 1e-12]
    if len(pos_closes) >= 22:
        log_rets = np.diff(np.log(pos_closes))
        ann_factor = math.sqrt(365.0 if sym.endswith("-USD") else 252.0)
        vol20 = float(np.std(log_rets[-20:])) * ann_factor * 100.0
        vol_parts.append(f"20d_ann_vol={vol20:.1f}%")
        if len(log_rets) >= 60:
            vol60 = float(np.std(log_rets[-60:])) * ann_factor * 100.0
            vol_parts.append(f"60d_ann_vol={vol60:.1f}%")
    vol_str = (", " + ", ".join(vol_parts)) if vol_parts else ""

    lines = [
        f"- {sym} latest ({last_d}): close={format(last_c, fmt)}, "
        f"10-bar range=[{format(lo_10, fmt)}, {format(hi_10, fmt)}]{vol_str}"
    ]

    if len(closes) < max(25, horizon + 10):
        if threshold is not None and last_c > 1e-12:
            lines.append(
                _format_threshold_gap_line(
                    last_c, fmt, threshold[0], threshold[1], len(bars)
                )
            )
        return lines

    if sym in _ADDITIVE_LEVEL_TICKERS:
        anchored = last_c + (closes[horizon:] - closes[:-horizon])
    else:
        valid_mask = closes[:-horizon] > 1e-12
        if not np.any(valid_mask):
            return lines
        anchored = last_c * (closes[horizon:][valid_mask] / closes[:-horizon][valid_mask])
    anchored = anchored[np.isfinite(anchored)]
    if len(anchored) >= 10:
        lines.append(
            _format_q_line(
                f"Empirical {horizon}-bar anchored ending level",
                anchored,
                digits=digits,
            )
        )
        if len(anchored) >= 80:
            q_1y = np.percentile(anchored, _PERCENTILES)
            q_60 = np.percentile(anchored[-60:], _PERCENTILES)
            q_blend = 0.5 * q_1y + 0.5 * q_60
            fmt_b = f".{digits}f"
            lines.append(
                f"  50/50 regime-blended {horizon}-bar anchored ending level: "
                f"P10={format(q_blend[0], fmt_b)}, P20={format(q_blend[1], fmt_b)}, "
                f"P40={format(q_blend[2], fmt_b)}, P60={format(q_blend[3], fmt_b)}, "
                f"P80={format(q_blend[4], fmt_b)}, P90={format(q_blend[5], fmt_b)}"
            )
        if threshold is not None:
            direction, target_val = threshold
            emp_prob = float(
                np.mean(anchored > target_val)
                if direction == "above"
                else np.mean(anchored < target_val)
            )
            lines.append(
                f"  Empirical {horizon}-bar probability of closing {direction} {target_val:g} "
                f"(from current {format(last_c, fmt)}, N={len(anchored)}): {emp_prob * 100.0:.1f}%"
            )
    return lines


def build_market_data_summary(
    question_text: str,
    resolution_criteria: str = "",
    fine_print: str = "",
    as_of_date: str | None = None,
    max_chars: int = 1300,
    extra_equity_query: str = "",
) -> str:
    """Build point-in-time-safe market OHLCV summary and empirical horizon quantiles."""
    tickers = extract_market_tickers(question_text, resolution_criteria, fine_print)
    if not tickers and as_of_date is None:
        eq_q = (extra_equity_query or "").strip() or _extract_equity_query_heuristic(
            question_text
        )
        if eq_q:
            resolved = search_yahoo_ticker(
                eq_q, hint_text=f"{question_text}\n{resolution_criteria}"
            )
            if resolved:
                tickers = [resolved]
    if not tickers:
        return ""

    is_crypto = all(t.endswith("-USD") for t in tickers)
    horizon = infer_horizon_trading_days(
        question_text,
        resolution_criteria,
        as_of_date=as_of_date,
        is_crypto=is_crypto,
    )

    bars_by_ticker: dict[str, list[Bar]] = {}
    for sym in tickers:
        if sym.endswith("-USD"):
            bars = fetch_coinbase_daily_bars(sym, as_of_date=as_of_date)
        else:
            bars = fetch_yahoo_daily_bars(sym, range_str="1y", as_of_date=as_of_date)
        if bars:
            bars_by_ticker[sym] = bars

    combined = f"{question_text}\n{resolution_criteria}\n{fine_print}"
    lines: list[str] = []
    if as_of_date is None and _EARNINGS_RE.search(combined) and tickers:
        lines.extend(fetch_nasdaq_earnings_consensus(tickers[0]))

    if not bars_by_ticker:
        return "\n".join(lines)[:max_chars]

    if (
        len(tickers) == 2
        and tickers[0] in bars_by_ticker
        and tickers[1] in bars_by_ticker
        and _SPREAD_RE.search(combined)
    ):
        lines.extend(
            _summarize_spread(
                tickers[0],
                bars_by_ticker[tickers[0]],
                tickers[1],
                bars_by_ticker[tickers[1]],
                horizon,
            )
        )
    elif _INTRADAY_MAX_RE.search(combined) and tickers[0] in bars_by_ticker:
        lines.extend(_summarize_intraday_max(tickers[0], bars_by_ticker[tickers[0]], horizon))
    else:
        threshold = _extract_price_threshold(question_text)
        for sym in tickers:
            if sym in bars_by_ticker:
                lines.extend(
                    _summarize_single_asset(
                        sym, bars_by_ticker[sym], horizon, threshold=threshold
                    )
                )

    return "\n".join(lines)[:max_chars]
