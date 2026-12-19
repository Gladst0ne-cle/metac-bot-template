"""Zero-cost multi-source forecasting research engine using stdlib and requests."""

from __future__ import annotations

import asyncio
import csv
import email.utils
from html.parser import HTMLParser
import io
import ipaddress
import json
import logging
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any

import requests

from market_data import build_market_data_summary, format_fred_horizon_quantiles

logger = logging.getLogger(__name__)

_HTTP_HEADERS = {"User-Agent": "MetaculusResearchBot/1.0 (+https://www.metaculus.com)"}
_BINARY_EXTS = (
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".zip",
    ".mp4",
    ".mp3",
    ".xlsx",
)
_FRED_ID_RE = re.compile(r"^[A-Z0-9_]{2,25}$")
_FRED_URL_RE = re.compile(r"fred\.stlouisfed\.org/series/([A-Z0-9_]{2,25})", re.I)
_URL_RE = re.compile(r"https?://[^\s\)\]>\"']+")


def _fallback_query(question_text: str, max_tokens: int = 12) -> str:
    tokens = re.sub(r"[^A-Za-z0-9\s\-]", " ", question_text).split()
    return " ".join(tokens[:max_tokens])[:120].strip()


def _is_safe_public_url(url: str) -> bool:
    """Reject internal/private hosts, metaculus.com, and non-HTML binary files."""
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    host = (parsed.hostname or "").lower().strip(".")
    if not host or host == "localhost" or host.endswith(".local"):
        return False
    if host == "metaculus.com" or host.endswith(".metaculus.com"):
        return False
    if any(parsed.path.lower().endswith(ext) for ext in _BINARY_EXTS):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
        ):
            return False
    except ValueError:
        pass
    return True


def extract_primary_urls(text: str, max_urls: int = 2) -> list[str]:
    """Extract deduplicated safe public URLs from question text or criteria."""
    seen: set[str] = set()
    urls: list[str] = []
    for raw in _URL_RE.findall(text or ""):
        cleaned = raw.rstrip(".,;:)]}>\"'")
        if cleaned not in seen and _is_safe_public_url(cleaned):
            seen.add(cleaned)
            urls.append(cleaned)
            if len(urls) >= max_urls:
                break
    return urls


_VOID_HTML_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img",
    "input", "link", "meta", "param", "source", "track", "wbr",
})
_SKIP_HTML_TAGS = frozenset({
    "script", "style", "noscript", "svg", "template", "iframe",
    "nav", "header", "footer", "aside", "form", "select", "menu", "button",
})
_SKIP_HTML_ROLES = frozenset({
    "navigation", "banner", "contentinfo", "complementary", "search", "menu", "menubar",
})
_SKIP_HTML_ATTR_RE = re.compile(
    r"(?:^|[\s_\-])(?:nav|navbar|sidebar|sidenav|breadcrumb|breadcrumbs|cookie|consent|"
    r"footer|header|toc|menu|skip|leftcol|doc_nav|docs_nav|lang|language)(?:$|[\s_\-])",
    re.I,
)
_MAIN_HTML_TAGS = frozenset({"main", "article"})
_BLOCK_HTML_TAGS = frozenset({
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "div",
    "section", "article", "main", "blockquote", "dd", "dt", "pre", "td", "th",
})
_SPA_HARD_SHELL_RE = re.compile(
    r"(?:loading map\.\.\.|you need to enable javascript|please enable javascript|"
    r"javascript is required|highest day:\s*no data|last updated\s*[—\-]\s*timeframe)",
    re.I,
)
_SPA_SHORT_SHELL_RE = re.compile(
    r"(?:checking your browser|just a moment\.\.\.|enable cookies|access denied|"
    r"403 forbidden|please wait while)",
    re.I,
)


def _fetch_wikipedia_url_extract(url: str, max_chars: int) -> str:
    """Fetch clean plain-text prose from Wikipedia Action API for /wiki/ article URLs."""
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except ValueError:
        return ""
    host = (parsed.hostname or "").lower().strip(".")
    if not host.endswith(".wikipedia.org") or not parsed.path.startswith("/wiki/"):
        return ""
    lang = host.split(".")[0]
    if lang in ("www", "m") or not re.match(r"^[a-z\-]{2,12}$", lang):
        return ""
    title = urllib.parse.unquote(parsed.path[len("/wiki/") :]).replace("_", " ").strip()
    if not title or ":" in title:
        return ""
    try:
        resp = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exchars": max_chars,
                "redirects": 1,
                "titles": title,
                "format": "json",
            },
            headers=_HTTP_HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        pages = (resp.json().get("query") or {}).get("pages") or {}
        for page in pages.values():
            extract = re.sub(r"\s+", " ", (page.get("extract") or "")).strip()
            if extract:
                return extract[:max_chars]
    except Exception as exc:
        logger.debug(f"Wikipedia URL API extract failed ({url}): {exc}")
    return ""


class _CleanHtmlExtractor(HTMLParser):
    """Extract main content blocks while stripping nav/sidebar/cookie/link-list chrome."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, bool, bool]] = []
        self.skip_count = 0
        self.main_count = 0
        self.a_depth = 0
        self.in_title = False
        self.title_parts: list[str] = []
        self.blocks: list[tuple[bool, str, int, int, str]] = []
        self._cur: list[Any] | None = None

    def _flush(self) -> None:
        if self._cur is not None:
            in_main, tag, _tot, lnk, parts = self._cur
            txt = re.sub(r"\s+", " ", "".join(parts)).strip()
            if txt:
                self.blocks.append((in_main, tag, len(txt), lnk, txt))
            self._cur = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "title":
            self.in_title = True
            return
        if t in _VOID_HTML_TAGS:
            if t == "br" and self._cur is not None:
                parts = self._cur[4]
                if parts and not parts[-1].endswith((" ", "\n")):
                    parts.append(" ")
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        role = attr_map.get("role", "").lower().strip()
        cls_id = f"{attr_map.get('id', '')} {attr_map.get('class', '')}"
        is_skip = (
            t in _SKIP_HTML_TAGS
            or role in _SKIP_HTML_ROLES
            or (
                t in ("div", "ul", "ol", "section", "aside")
                and bool(_SKIP_HTML_ATTR_RE.search(cls_id))
            )
        )
        is_main = (not is_skip) and (t in _MAIN_HTML_TAGS or role == "main")
        self.stack.append((t, is_skip, is_main))
        if is_skip:
            self._flush()
            self.skip_count += 1
        if is_main:
            self.main_count += 1
        if t == "a":
            self.a_depth += 1
        if self.skip_count == 0 and t in _BLOCK_HTML_TAGS:
            self._flush()
            self._cur = [self.main_count > 0, t, 0, 0, []]

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self.in_title = False
            return
        if t in _VOID_HTML_TAGS:
            return
        if t == "a" and self.a_depth > 0:
            self.a_depth -= 1
        if self.skip_count == 0 and t in _BLOCK_HTML_TAGS:
            self._flush()
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == t:
                for _, was_skip, was_main in self.stack[i:]:
                    if was_skip and self.skip_count > 0:
                        self.skip_count -= 1
                    if was_main and self.main_count > 0:
                        self.main_count -= 1
                del self.stack[i:]
                break

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title_parts.append(data)
            return
        if self.skip_count > 0 or not data:
            return
        if not data.strip():
            if self._cur is not None:
                parts = self._cur[4]
                if parts and not parts[-1][-1].isspace():
                    parts.append(" ")
            return
        if self._cur is None:
            self._cur = [self.main_count > 0, "div", 0, 0, []]
        parts = self._cur[4]
        if parts and not parts[-1][-1].isspace() and not data[0].isspace():
            parts.append(" ")
        parts.append(data)
        n = len(data.strip())
        self._cur[2] += n
        if self.a_depth > 0:
            self._cur[3] += n

    def extract(self, max_chars: int) -> str:
        self._flush()

        def _filter_blocks(blks: list[tuple[bool, str, int, int, str]]) -> str:
            out: list[str] = []
            for _, tag, tot, lnk, txt in blks:
                if tot < 120 and lnk >= 0.8 * tot and tag not in ("h1", "h2", "h3"):
                    continue
                out.append(txt)
            return "\n".join(out)

        main_txt = _filter_blocks([b for b in self.blocks if b[0]])
        all_txt = _filter_blocks(self.blocks)
        chosen = main_txt if len(main_txt) >= 180 else all_txt
        title = re.sub(r"\s+", " ", "".join(self.title_parts)).strip()
        if title and title.lower() not in chosen[:200].lower():
            chosen = f"{title}\n{chosen}" if chosen else title
        return chosen[:max_chars]


def _extract_clean_html_text(raw_html: str, max_chars: int = 1200) -> str:
    """Parse HTML to clean main-content text and reject unrendered JS/SPA shells."""
    if not raw_html:
        return ""
    parser = _CleanHtmlExtractor()
    parser.feed(raw_html)
    parser.close()
    chosen = parser.extract(max_chars * 2)
    if not chosen:
        return ""
    if _SPA_HARD_SHELL_RE.search(chosen):
        return ""
    if len(chosen) < 600 and _SPA_SHORT_SHELL_RE.search(chosen):
        return ""
    return chosen[:max_chars]


def fetch_primary_url_excerpt(url: str, max_chars: int = 1200) -> str:
    """Fetch a public resolution/reference webpage and extract clean plain text."""
    if not _is_safe_public_url(url):
        return ""
    wiki_ext = _fetch_wikipedia_url_extract(url, max_chars)
    if wiki_ext:
        return wiki_ext
    try:
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=10, stream=True)
        resp.raise_for_status()
        if not _is_safe_public_url(resp.url):
            return ""
        wiki_redir = _fetch_wikipedia_url_extract(resp.url, max_chars)
        if wiki_redir:
            return wiki_redir
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if ctype and not any(t in ctype for t in ("text/html", "text/plain", "xml", "json")):
            return ""
        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=16384):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total >= 200_000:
                break
        raw_text = b"".join(chunks).decode(resp.encoding or "utf-8", errors="replace")
        head_low = raw_text[:2000].lower()
        is_html = "html" in ctype or (
            not ctype and any(tok in head_low for tok in ("<html", "<body", "<div", "<p"))
        )
        if is_html:
            return _extract_clean_html_text(raw_text, max_chars)
        clean = re.sub(r"\s+", " ", raw_text).strip()
        return clean[:max_chars] if clean else ""
    except Exception as exc:
        logger.debug(f"Primary URL fetch failed ({url}): {exc}")
        return ""


def _parse_rss_datetime(pub_date: str) -> datetime | None:
    if not pub_date:
        return None
    try:
        dt = email.utils.parsedate_to_datetime(pub_date.strip())
    except Exception:
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def fetch_google_news_rss(
    queries: list[str],
    as_of_date: str | None = None,
    max_items: int = 10,
    max_chars: int = 2200,
) -> str:
    """Fetch deduplicated Google News RSS items with optional strict as_of_date filter."""
    collected: list[tuple[float, str, str, str]] = []
    seen_titles: set[str] = set()
    clean_queries = [q.strip()[:120] for q in queries if q and q.strip()][:3]

    for q in clean_queries:
        search_q = f"{q} before:{as_of_date}" if as_of_date else q
        try:
            resp = requests.get(
                "https://news.google.com/rss/search",
                params={"q": search_q, "hl": "en-US", "gl": "US", "ceid": "US:en"},
                headers=_HTTP_HEADERS,
                timeout=10,
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
        except Exception as exc:
            logger.debug(f"Google News RSS query failed ({q}): {exc}")
            continue

        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            source = (item.findtext("source") or "").strip()
            if not title:
                continue
            dt = _parse_rss_datetime(pub_raw)
            if as_of_date:
                if dt is None or dt.date().isoformat() > as_of_date:
                    continue
            norm = re.sub(r"\W+", " ", title.lower()).strip()
            if not norm or norm in seen_titles:
                continue
            seen_titles.add(norm)
            date_str = dt.date().isoformat() if dt else pub_raw[:16]
            ts = dt.timestamp() if dt else 0.0
            collected.append((ts, date_str, title, source))

    collected.sort(key=lambda row: row[0], reverse=True)
    lines = []
    for _, date_str, title, source in collected[:max_items]:
        src_suffix = f" ({source})" if source else ""
        date_prefix = f"[{date_str}] " if date_str else ""
        lines.append(f"- {date_prefix}{title}{src_suffix}")
    return "\n".join(lines)[:max_chars]


def fetch_fred_series(
    series_ids: list[str],
    as_of_date: str | None = None,
    max_series: int = 2,
) -> str:
    """Fetch St. Louis Fed FRED CSV observations filtered by <= as_of_date."""
    valid_ids: list[str] = []
    for raw_id in series_ids:
        sid = (raw_id or "").strip().upper()
        if sid and _FRED_ID_RE.match(sid) and sid not in valid_ids:
            valid_ids.append(sid)
        if len(valid_ids) >= max_series:
            break

    blocks: list[str] = []
    fred_headers = {**_HTTP_HEADERS, "Connection": "close"}
    for sid in valid_ids:
        try:
            resp = None
            for attempt in range(2):
                try:
                    resp = requests.get(
                        "https://fred.stlouisfed.org/graph/fredgraph.csv",
                        params={"id": sid},
                        headers=fred_headers,
                        timeout=10,
                    )
                    resp.raise_for_status()
                    break
                except requests.RequestException as exc:
                    if attempt == 0:
                        time.sleep(0.8)
                        continue
                    raise exc
            assert resp is not None
            reader = csv.reader(io.StringIO(resp.text))
            next(reader, None)  # skip header
            rows: list[tuple[str, float]] = []
            for row in reader:
                if len(row) < 2:
                    continue
                obs_date, raw_val = row[0].strip(), row[1].strip()
                if not obs_date or raw_val in ("", "."):
                    continue
                if as_of_date and obs_date > as_of_date:
                    continue
                try:
                    rows.append((obs_date, float(raw_val)))
                except ValueError:
                    continue
            if not rows:
                continue
            recent = rows[-6:]
            obs_str = ", ".join(f"{d}: {v:g}" for d, v in recent)
            delta_str = ""
            if len(recent) >= 2:
                prev_v, last_v = recent[-2][1], recent[-1][1]
                diff = last_v - prev_v
                if abs(prev_v) > 1e-12:
                    pct = (diff / abs(prev_v)) * 100.0
                    delta_str = f" (latest delta: {diff:+g}, {pct:+.2f}%)"
                else:
                    delta_str = f" (latest delta: {diff:+g})"
            entry = f"- FRED {sid}: {obs_str}{delta_str}"
            q_line = format_fred_horizon_quantiles(sid, rows, horizon_obs=10)
            if q_line:
                entry += f"\n{q_line}"
            blocks.append(entry)
        except Exception as exc:
            logger.debug(f"FRED fetch failed ({sid}): {exc}")
    return "\n".join(blocks)


def _format_polymarket_hit(m: dict[str, Any]) -> str | None:
    if m.get("closed"):
        return None
    vol = float(m.get("volumeNum") or m.get("volume") or 0)
    if vol < 1000:
        return None
    q_title = (m.get("question") or m.get("groupItemTitle") or "").strip()
    if not q_title:
        return None
    try:
        outcomes = m.get("outcomes")
        prices = m.get("outcomePrices")
        if isinstance(outcomes, str):
            outcomes = json.loads(outcomes)
        if isinstance(prices, str):
            prices = json.loads(prices)
        if not outcomes or not prices or len(outcomes) != len(prices):
            return None
        pairs = ", ".join(
            f"{o}={float(p) * 100:.1f}%" for o, p in list(zip(outcomes, prices))[:4]
        )
        end_date = str(m.get("endDate") or "")[:10]
        end_tag = f" | ends={end_date}" if end_date else ""
        return f"- [Polymarket | vol=${vol:,.0f}{end_tag}] {q_title}: {pairs}"
    except Exception:
        return None


def fetch_prediction_markets(query: str, max_chars: int = 1600) -> str:
    """Query Polymarket and Manifold public APIs for live market odds."""
    q = (query or "").strip()[:100]
    if not q:
        return ""
    lines: list[str] = []

    try:
        r_poly = requests.get(
            "https://gamma-api.polymarket.com/public-search",
            params={"q": q, "limit_per_type": 6},
            headers=_HTTP_HEADERS,
            timeout=10,
        )
        r_poly.raise_for_status()
        poly_added = 0
        for ev in r_poly.json().get("events") or []:
            ev_added = 0
            for m in ev.get("markets") or []:
                formatted = _format_polymarket_hit(m)
                if formatted:
                    lines.append(formatted)
                    ev_added += 1
                    poly_added += 1
                    if ev_added >= 6 or poly_added >= 8:
                        break
            if poly_added >= 8:
                break
    except Exception as exc:
        logger.debug(f"Polymarket search failed ({q}): {exc}")

    try:
        r_man = requests.get(
            "https://api.manifold.markets/v0/search-markets",
            params={"term": q, "filter": "open", "sort": "liquidity", "limit": 3},
            headers=_HTTP_HEADERS,
            timeout=10,
        )
        r_man.raise_for_status()
        for m in r_man.json() or []:
            title = (m.get("question") or "").strip()
            prob = m.get("probability")
            bettors = m.get("uniqueBettorCount") or 0
            if title and prob is not None and bettors >= 5:
                close_ms = m.get("closeTime")
                end_tag = ""
                if isinstance(close_ms, (int, float)) and close_ms > 0:
                    try:
                        end_tag = " | ends=" + datetime.fromtimestamp(
                            float(close_ms) / 1000.0, tz=timezone.utc
                        ).strftime("%Y-%m-%d")
                    except (OverflowError, OSError, ValueError):
                        end_tag = ""
                lines.append(
                    f"- [Manifold | {bettors} traders{end_tag}] {title}: Yes={float(prob) * 100:.1f}%"
                )
    except Exception as exc:
        logger.debug(f"Manifold search failed ({q}): {exc}")

    return "\n".join(lines)[:max_chars]


def fetch_wikipedia_summary(query: str, max_chars: int = 550) -> str:
    """Fetch top matching Wikipedia article intro summary."""
    q = (query or "").strip()[:100]
    if not q:
        return ""
    try:
        r_search = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": q,
                "srlimit": 1,
                "format": "json",
            },
            headers=_HTTP_HEADERS,
            timeout=8,
        )
        r_search.raise_for_status()
        hits = r_search.json().get("query", {}).get("search") or []
        if not hits:
            return ""
        title = hits[0].get("title")
        if not title:
            return ""
        r_ext = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "titles": title,
                "format": "json",
            },
            headers=_HTTP_HEADERS,
            timeout=8,
        )
        r_ext.raise_for_status()
        pages = r_ext.json().get("query", {}).get("pages") or {}
        for page in pages.values():
            extract = re.sub(r"\s+", " ", (page.get("extract") or "")).strip()
            if extract:
                return f"[{title}] {extract}"[:max_chars]
    except Exception as exc:
        logger.debug(f"Wikipedia summary failed ({q}): {exc}")
    return ""


async def _plan_queries(
    question_text: str,
    resolution_criteria: str,
    planner_llm: Any | None,
) -> dict[str, Any]:
    fb = _fallback_query(question_text)
    default_plan: dict[str, Any] = {
        "news_queries": [fb] if fb else [],
        "market_query": " ".join(fb.split()[:6]),
        "wiki_query": " ".join(fb.split()[:5]),
        "fred_series_ids": [],
        "equity_query": "",
    }
    if planner_llm is None:
        return default_plan

    prompt = (
        "Extract crisp English search queries for researching this forecasting question.\n"
        "Return ONLY valid JSON with keys:\n"
        '- "news_queries": list of 2 or 3 short focused keyword search strings (3-7 words each). '
        'For officeholder/incumbent status questions ("still serving", "exercising the duties", "remain"), '
        "make one query explicitly target breaking status changes (e.g. \"<person/role> resign OR impeached OR suspended OR removed\").\n"
        '- "market_query": 2-5 word query for Polymarket/Manifold\n'
        '- "wiki_query": 2-5 word entity/topic for Wikipedia\n'
        '- "fred_series_ids": list of 0-2 exact uppercase FRED series IDs if macroeconomic '
        "(e.g. DFF, CPIAUCSL, UNRATE, GDP), else []\n"
        '- "equity_query": exact company name or ticker ONLY if the question asks about a public stock/ETF/share price '
        'or public company earnings/EPS/revenue/operating income/free cash flow '
        '(e.g. "Swara Baby Products", "NIKE", "Micron", "SPCX"), else ""\n\n'
        f"Question: {question_text}\n"
        f"Resolution criteria: {resolution_criteria[:600]}"
    )
    try:
        raw = await planner_llm.invoke(prompt)
        cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            return default_plan
        parsed = json.loads(cleaned[start : end + 1])
        news_q = [str(x).strip() for x in (parsed.get("news_queries") or []) if str(x).strip()]
        return {
            "news_queries": news_q[:3] or default_plan["news_queries"],
            "market_query": str(parsed.get("market_query") or default_plan["market_query"]).strip(),
            "wiki_query": str(parsed.get("wiki_query") or default_plan["wiki_query"]).strip(),
            "fred_series_ids": [
                str(x).strip().upper() for x in (parsed.get("fred_series_ids") or [])
            ][:2],
            "equity_query": str(parsed.get("equity_query") or "").strip()[:80],
        }
    except Exception as exc:
        logger.debug(f"Query planner fell back to heuristic query: {exc}")
        return default_plan


async def build_free_research_report(
    question_text: str,
    resolution_criteria: str,
    fine_print: str,
    background_info: str,
    planner_llm: Any | None = None,
    as_of_date: str | None = None,
    max_total_chars: int = 5600,
) -> str:
    """Build a multi-source zero-cost research dossier with strict point-in-time safety."""
    plan = await _plan_queries(question_text, resolution_criteria, planner_llm)
    combined_txt = f"{question_text}\n{resolution_criteria}\n{fine_print}\n{background_info}"
    fred_ids = list(plan["fred_series_ids"])
    for m in _FRED_URL_RE.findall(combined_txt):
        if m.upper() not in fred_ids:
            fred_ids.append(m.upper())

    equity_hint = str(plan.get("equity_query") or "") if as_of_date is None else ""
    tasks: dict[str, asyncio.Future[str] | Any] = {
        "market_quant": asyncio.to_thread(
            build_market_data_summary,
            question_text,
            resolution_criteria,
            fine_print,
            as_of_date,
            1600,
            equity_hint,
        ),
        "news": asyncio.to_thread(
            fetch_google_news_rss, plan["news_queries"], as_of_date
        ),
        "fred": asyncio.to_thread(fetch_fred_series, fred_ids, as_of_date),
    }

    # Skip live reference pages, markets, and Wikipedia during historical backtests
    primary_urls: list[str] = []
    if as_of_date is None:
        primary_urls = extract_primary_urls(f"{resolution_criteria}\n{fine_print}", max_urls=2)
        if not primary_urls:
            primary_urls = extract_primary_urls(background_info, max_urls=1)
        for idx, u in enumerate(primary_urls):
            tasks[f"url_{idx}"] = asyncio.to_thread(fetch_primary_url_excerpt, u)
        tasks["markets"] = asyncio.to_thread(
            fetch_prediction_markets, plan["market_query"]
        )
        tasks["wiki"] = asyncio.to_thread(fetch_wikipedia_summary, plan["wiki_query"])

    keys = list(tasks.keys())
    results = await asyncio.gather(*tasks.values(), return_exceptions=True)
    outputs = {
        k: (r if isinstance(r, str) else "") for k, r in zip(keys, results)
    }

    url_blocks = [
        f"Source ({primary_urls[i]}):\n{outputs[f'url_{i}']}"
        for i in range(len(primary_urls))
        if outputs.get(f"url_{i}")
    ]
    ordered_sections: list[str] = []
    if outputs.get("market_quant"):
        ordered_sections.append(
            "### Quantitative Market Data & Empirical Horizon Quantiles\n"
            + outputs["market_quant"][:1600]
        )
    if url_blocks:
        ordered_sections.append(
            "### Primary Resolution / Reference Pages\n"
            + "\n\n".join(url_blocks)[:2000]
        )
    if outputs.get("fred"):
        ordered_sections.append(
            "### Official Macro Data (FRED)\n" + outputs["fred"][:950]
        )
    if outputs.get("markets"):
        ordered_sections.append(
            "### External Prediction Market Benchmarks (Verify Criteria Match)\n"
            + outputs["markets"][:1600]
        )
    if outputs.get("news"):
        ordered_sections.append(
            "### Recent News Headlines (Google News RSS)\n" + outputs["news"][:2200]
        )
    if outputs.get("wiki"):
        ordered_sections.append(
            "### Background Reference (Wikipedia)\n" + outputs["wiki"][:550]
        )

    final_sections: list[str] = []
    used = 0
    for sec in ordered_sections:
        sep = 2 if final_sections else 0
        remaining = max_total_chars - used - sep
        if remaining <= 40:
            break
        clipped = sec[:remaining]
        final_sections.append(clipped)
        used += sep + len(clipped)

    return "\n\n".join(final_sections)[:max_total_chars]
