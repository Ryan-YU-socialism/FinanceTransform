"""真实金融行情数据加载、清洗、双时间戳校准与本地缓存。

支持：
1. Binance 现货公开历史 K 线 (REST `/api/v3/klines`，自动遵守系统代理且无需 API Key)；
2. Yahoo Finance 公开股票/ETF/指数历史 K 线；
3. 本地 JSON / CSV 加载与缓存（统一转换为严格满足 ``validate_bar`` 的 ``PointInTimeBar``）。

防偷看时间戳约定：
- ``event_ns``: K 线周期起始时间（纳秒）；
- ``available_ns``: K 线收盘完成时间（纳秒，`available_ns >= event_ns`），
  即模型只能在 K 线真正走完之后才观测到该根 Bar，天然过滤未收盘 Bar。
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable

from financetransform.causal.barrier import validate_bar
from financetransform.domain import PointInTimeBar

_BINANCE_INTERVAL_MS: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}

_YAHOO_INTERVAL_MS: dict[str, int] = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "1d": 86_400_000,
    "1wk": 7 * 86_400_000,
}


def _default_http_get(url: str, timeout: float = 15.0) -> bytes:
    """使用标准库发起 GET 请求（自动继承系统代理配置）。"""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) FinanceTransform/0.1",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


def _http_get_with_retry(
    getter: Callable[[str, float], bytes],
    url: str,
    timeout: float,
    *,
    max_retries: int = 3,
    retry_backoff: float = 0.5,
) -> bytes:
    """对瞬态网络异常与限流（429/5xx）执行指数退避重试。"""
    attempts = max(1, int(max_retries) + 1)
    for attempt in range(attempts):
        try:
            return getter(url, timeout)
        except urllib.error.HTTPError as exc:
            if exc.code not in _RETRYABLE_HTTP_CODES or attempt + 1 >= attempts:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = retry_backoff * (2 ** attempt)
            if retry_after is not None:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
            if delay > 0.0:
                time.sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt + 1 >= attempts:
                raise
            delay = retry_backoff * (2 ** attempt)
            if delay > 0.0:
                time.sleep(delay)
    raise RuntimeError(f"HTTP 请求重试耗尽: {url}")


def sanitize_and_build_bar(
    *,
    instrument: str,
    event_ns: int,
    available_ns: int,
    open_p: float,
    high_p: float,
    low_p: float,
    close_p: float,
    volume: float,
    sequence: int = 0,
    funding_rate: float = 0.0,
    spread_bps: float = 2.0,
) -> PointInTimeBar | None:
    """清洗 OHLCV 并构造通过 ``validate_bar`` 校验的 ``PointInTimeBar``；异常数据返回 ``None``。"""
    vals = (open_p, high_p, low_p, close_p, volume, funding_rate, spread_bps)
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vals):
        return None
    o, h, l, c = float(open_p), float(high_p), float(low_p), float(close_p)
    vol = max(0.0, float(volume))
    if o <= 0.0 or c <= 0.0 or l <= 0.0 or h <= 0.0:
        return None
    # 修正极少数数据源因舍入导致的 high/low 轻微越界
    fixed_high = max(h, o, c)
    fixed_low = min(l, o, c)
    if fixed_low <= 0.0:
        return None
    avail = max(int(available_ns), int(event_ns))
    bar = PointInTimeBar(
        instrument=instrument,
        event_ns=int(event_ns),
        available_ns=avail,
        open=o,
        high=fixed_high,
        low=fixed_low,
        close=c,
        volume=vol,
        revision=0,
        sequence=int(sequence),
        funding_rate=float(funding_rate),
        spread_bps=max(0.0, float(spread_bps)),
    )
    validate_bar(bar)
    return bar


def _finalize_bars(bars: Iterable[PointInTimeBar]) -> tuple[PointInTimeBar, ...]:
    """按 event_ns 排序去重并重编 sequence，保证严格递增因果序列。"""
    by_event: dict[int, PointInTimeBar] = {}
    for b in bars:
        by_event[b.event_ns] = b
    ordered: list[PointInTimeBar] = []
    prev_avail = -1
    for seq, event_ns in enumerate(sorted(by_event)):
        raw = by_event[event_ns]
        avail = max(raw.available_ns, prev_avail)
        bar = PointInTimeBar(
            instrument=raw.instrument,
            event_ns=raw.event_ns,
            available_ns=avail,
            open=raw.open,
            high=raw.high,
            low=raw.low,
            close=raw.close,
            volume=raw.volume,
            revision=0,
            sequence=seq,
            funding_rate=raw.funding_rate,
            spread_bps=raw.spread_bps,
        )
        validate_bar(bar)
        ordered.append(bar)
        prev_avail = avail
    return tuple(ordered)


def fetch_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    total_bars: int = 720,
    *,
    instrument: str | None = None,
    spread_bps: float = 2.0,
    timeout: float = 15.0,
    now_ms: int | None = None,
    http_get: Callable[[str, float], bytes] | None = None,
    page_delay_s: float = 0.15,
    max_retries: int = 3,
    retry_backoff: float = 0.5,
) -> tuple[PointInTimeBar, ...]:
    """从 Binance 公开现货 REST 接口分页拉取已收盘历史 K 线并转为 ``PointInTimeBar``。"""
    if interval not in _BINANCE_INTERVAL_MS:
        raise ValueError(f"不支持的 Binance 周期: {interval}，可选 {sorted(_BINANCE_INTERVAL_MS)}")
    if total_bars <= 0:
        raise ValueError("total_bars 必须为正整数")

    getter = http_get or _default_http_get
    is_live_http = http_get is None
    inst = instrument or (f"{symbol[:-4]}/USDT" if symbol.endswith("USDT") and len(symbol) > 4 else symbol)
    cur_now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    end_time: int | None = None
    collected_by_event: dict[int, PointInTimeBar] = {}
    page_idx = 0

    while len(collected_by_event) < total_bars:
        if page_idx > 0 and is_live_http and page_delay_s > 0.0:
            time.sleep(page_delay_s)
        batch_limit = min(1000, total_bars - len(collected_by_event) + 2)
        params: dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": batch_limit}
        if end_time is not None:
            params["endTime"] = end_time
        url = f"https://api.binance.com/api/v3/klines?{urllib.parse.urlencode(params)}"
        payload = json.loads(
            _http_get_with_retry(
                getter,
                url,
                timeout,
                max_retries=max_retries,
                retry_backoff=retry_backoff if is_live_http else 0.0,
            ).decode("utf-8")
        )
        page_idx += 1
        if not isinstance(payload, list) or not payload:
            break

        earliest_open = int(payload[0][0])
        for row in payload:
            open_ms = int(row[0])
            close_ms = int(row[6])
            # 过滤尚未收盘的当前实时 K 线，避免使用未定型极值
            if close_ms > cur_now_ms:
                continue
            bar = sanitize_and_build_bar(
                instrument=inst,
                event_ns=open_ms * 1_000_000,
                available_ns=close_ms * 1_000_000,
                open_p=float(row[1]),
                high_p=float(row[2]),
                low_p=float(row[3]),
                close_p=float(row[4]),
                volume=float(row[5]),
                spread_bps=spread_bps,
            )
            if bar is not None:
                collected_by_event[bar.event_ns] = bar

        next_end_time = earliest_open - 1
        if len(payload) < batch_limit or earliest_open <= 0:
            break
        if end_time is not None and next_end_time >= end_time:
            break
        end_time = next_end_time

    finalized = _finalize_bars(collected_by_event.values())
    if len(finalized) > total_bars:
        finalized = _finalize_bars(finalized[-total_bars:])
    if not finalized:
        raise RuntimeError(f"未能从 Binance 获取有效 K 线: {symbol} {interval}")
    return finalized


def fetch_yahoo_klines(
    symbol: str = "SPY",
    range_: str = "2y",
    interval: str = "1d",
    *,
    instrument: str | None = None,
    spread_bps: float = 1.5,
    timeout: float = 15.0,
    now_ms: int | None = None,
    http_get: Callable[[str, float], bytes] | None = None,
    max_retries: int = 3,
    retry_backoff: float = 0.5,
) -> tuple[PointInTimeBar, ...]:
    """从 Yahoo Finance 公开 Chart 接口拉取历史 K 线并转为 ``PointInTimeBar``。"""
    if interval not in _YAHOO_INTERVAL_MS:
        raise ValueError(f"不支持的 Yahoo 周期: {interval}，可选 {sorted(_YAHOO_INTERVAL_MS)}")
    getter = http_get or _default_http_get
    is_live_http = http_get is None
    inst = instrument or symbol
    params = urllib.parse.urlencode({"range": range_, "interval": interval})
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}?{params}"
    raw = json.loads(
        _http_get_with_retry(
            getter,
            url,
            timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff if is_live_http else 0.0,
        ).decode("utf-8")
    )
    chart = raw.get("chart", {})
    results = chart.get("result") or []
    if not results:
        err = chart.get("error")
        raise RuntimeError(f"Yahoo Finance 未返回数据: {symbol}" + (f" ({err})" if err else ""))

    res = results[0]
    timestamps = res.get("timestamp") or []
    quote = (res.get("indicators", {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    bar_ms = _YAHOO_INTERVAL_MS[interval]
    cur_now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    collected: list[PointInTimeBar] = []
    for ts_s, o, h, l, c, v in zip(timestamps, opens, highs, lows, closes, volumes):
        if any(x is None for x in (ts_s, o, h, l, c)):
            continue
        open_ms = int(ts_s) * 1000
        close_ms = open_ms + bar_ms - 1
        if close_ms > cur_now_ms:
            continue
        bar = sanitize_and_build_bar(
            instrument=inst,
            event_ns=open_ms * 1_000_000,
            available_ns=close_ms * 1_000_000,
            open_p=float(o),
            high_p=float(h),
            low_p=float(l),
            close_p=float(c),
            volume=0.0 if v is None else float(v),
            spread_bps=spread_bps,
        )
        if bar is not None:
            collected.append(bar)

    finalized = _finalize_bars(collected)
    if not finalized:
        raise RuntimeError(f"Yahoo Finance 返回数据经清洗后为空: {symbol}")
    return finalized


def fetch_eastmoney_klines(
    secid: str = "1.510300",
    *,
    limit: int = 1300,
    klt: int = 101,
    fqt: int = 1,
    instrument: str | None = None,
    spread_bps: float = 2.0,
    timeout: float = 15.0,
    now_ms: int | None = None,
    http_get: Callable[[str, float], bytes] | None = None,
    max_retries: int = 3,
    retry_backoff: float = 0.5,
) -> tuple[PointInTimeBar, ...]:
    """从东方财富公开行情接口拉取 A 股/ETF 前复权日线（``klt=101, fqt=1``）并转为 ``PointInTimeBar``。

    ``secid`` 格式：沪市 ``1.510300``，深市 ``0.159915``。
    """
    if klt != 101:
        raise ValueError("目前 fetch_eastmoney_klines 仅支持日线 klt=101")
    getter = http_get or _default_http_get
    is_live_http = http_get is None
    params = urllib.parse.urlencode(
        {
            "secid": secid,
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56",
            "klt": klt,
            "fqt": fqt,
            "end": "20500101",
            "lmt": limit,
        }
    )
    url = f"https://push2his.eastmoney.com/api/qt/stock/kline/get?{params}"
    raw = json.loads(
        _http_get_with_retry(
            getter,
            url,
            timeout,
            max_retries=max_retries,
            retry_backoff=retry_backoff if is_live_http else 0.0,
        ).decode("utf-8")
    )
    data = raw.get("data") or {}
    klines = data.get("klines") or []
    if not klines:
        raise RuntimeError(f"东方财富未返回 K 线数据: {secid}")

    inst = instrument or str(data.get("code") or secid)
    tz_cst = dt.timezone(dt.timedelta(hours=8))
    cur_now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    collected: list[PointInTimeBar] = []
    for row_str in klines:
        parts = str(row_str).split(",")
        if len(parts) < 6:
            continue
        date_str = parts[0].strip()
        d = dt.date.fromisoformat(date_str)
        open_dt = dt.datetime(d.year, d.month, d.day, 9, 30, 0, tzinfo=tz_cst)
        close_dt = dt.datetime(d.year, d.month, d.day, 15, 0, 0, tzinfo=tz_cst)
        open_ms = int(open_dt.timestamp() * 1000)
        close_ms = int(close_dt.timestamp() * 1000)
        if close_ms > cur_now_ms:
            continue
        bar = sanitize_and_build_bar(
            instrument=inst,
            event_ns=open_ms * 1_000_000,
            available_ns=close_ms * 1_000_000,
            open_p=float(parts[1]),
            close_p=float(parts[2]),
            high_p=float(parts[3]),
            low_p=float(parts[4]),
            volume=float(parts[5]),
            spread_bps=spread_bps,
        )
        if bar is not None:
            collected.append(bar)

    finalized = _finalize_bars(collected)
    if not finalized:
        raise RuntimeError(f"东方财富返回 K 线经清洗后为空: {secid}")
    return finalized


def save_bars_json(path: str | Path, bars: Iterable[PointInTimeBar]) -> Path:
    """将 ``PointInTimeBar`` 序列序列化为 JSON 缓存文件。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "instrument": b.instrument,
            "event_ns": b.event_ns,
            "available_ns": b.available_ns,
            "open": b.open,
            "high": b.high,
            "low": b.low,
            "close": b.close,
            "volume": b.volume,
            "revision": b.revision,
            "sequence": b.sequence,
            "funding_rate": b.funding_rate,
            "spread_bps": b.spread_bps,
        }
        for b in bars
    ]
    target.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return target


def load_bars_json(path: str | Path) -> tuple[PointInTimeBar, ...]:
    """从 JSON 缓存文件读取 ``PointInTimeBar`` 序列并校验因果单调性。"""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    bars = [PointInTimeBar(**row) for row in rows]
    return _finalize_bars(bars)


def load_bars_csv(
    path: str | Path,
    *,
    instrument: str,
    interval_ms: int = 3_600_000,
    spread_bps: float = 2.0,
) -> tuple[PointInTimeBar, ...]:
    """从标准 OHLCV CSV 读取行情（列需含 timestamp/open/high/low/close/volume）。"""
    collected: list[PointInTimeBar] = []
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_ts = int(float(row.get("timestamp_ms") or row.get("timestamp") or row["event_ns"]))
            if "event_ns" in row and row["event_ns"]:
                event_ns = int(row["event_ns"])
                avail_ns = int(row.get("available_ns") or (event_ns + max(1, interval_ms - 1) * 1_000_000))
            else:
                open_ms = raw_ts if raw_ts > 10_000_000_000 else raw_ts * 1000
                event_ns = open_ms * 1_000_000
                avail_ns = (open_ms + max(1, interval_ms - 1)) * 1_000_000
            bar = sanitize_and_build_bar(
                instrument=instrument,
                event_ns=event_ns,
                available_ns=avail_ns,
                open_p=float(row["open"]),
                high_p=float(row["high"]),
                low_p=float(row["low"]),
                close_p=float(row["close"]),
                volume=float(row.get("volume", 0.0)),
                spread_bps=float(row.get("spread_bps", spread_bps)),
            )
            if bar is not None:
                collected.append(bar)
    finalized = _finalize_bars(collected)
    if not finalized:
        raise ValueError(f"CSV 文件中无有效行情数据: {path}")
    return finalized


__all__ = [
    "fetch_binance_klines",
    "fetch_eastmoney_klines",
    "fetch_yahoo_klines",
    "load_bars_csv",
    "load_bars_json",
    "sanitize_and_build_bar",
    "save_bars_json",
]
