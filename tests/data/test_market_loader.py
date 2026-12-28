"""真实行情加载器与双时间戳因果校验单元测试（全离线 mock HTTP）。"""

from __future__ import annotations

import json
from pathlib import Path

from financetransform.causal import PointInTimeDataFeed
from financetransform.data import (
    fetch_binance_klines,
    fetch_eastmoney_klines,
    fetch_yahoo_klines,
    load_bars_csv,
    load_bars_json,
    sanitize_and_build_bar,
    save_bars_json,
)


def test_sanitize_fixes_ohlc_and_rejects_invalid() -> None:
    assert sanitize_and_build_bar(
        instrument="BTC/USDT",
        event_ns=1_000,
        available_ns=2_000,
        open_p=100.0,
        high_p=99.0,  # 轻微小于 open
        low_p=101.0,  # 轻微大于 close
        close_p=99.5,
        volume=10.0,
    ) == sanitize_and_build_bar(
        instrument="BTC/USDT",
        event_ns=1_000,
        available_ns=2_000,
        open_p=100.0,
        high_p=100.0,
        low_p=99.5,
        close_p=99.5,
        volume=10.0,
    )
    assert sanitize_and_build_bar(
        instrument="BTC/USDT",
        event_ns=1_000,
        available_ns=2_000,
        open_p=-1.0,
        high_p=10.0,
        low_p=1.0,
        close_p=5.0,
        volume=1.0,
    ) is None


def test_fetch_binance_klines_filters_unclosed_and_feeds_pit() -> None:
    rows = [
        [1_700_000_000_000, "100.0", "102.0", "99.0", "101.0", "50.0", 1_700_003_599_999],
        [1_700_003_600_000, "101.0", "103.0", "100.5", "102.5", "60.0", 1_700_007_199_999],
        # 未收盘的当前 K 线应被过滤
        [1_700_007_200_000, "102.5", "104.0", "102.0", "103.0", "12.0", 1_700_010_799_999],
    ]

    def fake_get(_url: str, _timeout: float) -> bytes:
        return json.dumps(rows).encode("utf-8")

    bars = fetch_binance_klines(
        "BTCUSDT",
        interval="1h",
        total_bars=10,
        now_ms=1_700_007_500_000,
        http_get=fake_get,
    )
    assert len(bars) == 2
    assert bars[0].event_ns < bars[0].available_ns < bars[1].event_ns < bars[1].available_ns
    feed = PointInTimeDataFeed(bars)
    assert len(feed.decision_times("BTC/USDT")) == 2


def test_fetch_yahoo_klines_skips_nulls() -> None:
    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1_700_000_000, 1_700_086_400, 1_700_172_800],
                    "indicators": {
                        "quote": [
                            {
                                "open": [450.0, None, 452.0],
                                "high": [455.0, None, 456.0],
                                "low": [449.0, None, 451.0],
                                "close": [453.0, None, 455.0],
                                "volume": [1000, None, 1200],
                            }
                        ]
                    },
                }
            ]
        }
    }
    bars = fetch_yahoo_klines(
        "SPY",
        interval="1d",
        now_ms=1_700_500_000_000,
        http_get=lambda _u, _t: json.dumps(payload).encode("utf-8"),
    )
    assert len(bars) == 2
    assert bars[0].instrument == "SPY"
    assert bars[1].close == 455.0


def test_json_and_csv_roundtrip(tmp_path: Path) -> None:
    b0 = sanitize_and_build_bar(
        instrument="SPY",
        event_ns=1_700_000_000_000_000_000,
        available_ns=1_700_086_400_000_000_000,
        open_p=500.0,
        high_p=505.0,
        low_p=498.0,
        close_p=502.0,
        volume=10_000.0,
    )
    assert b0 is not None
    json_path = save_bars_json(tmp_path / "bars.json", [b0])
    loaded = load_bars_json(json_path)
    assert loaded == (b0,)

    csv_path = tmp_path / "bars.csv"
    csv_path.write_text(
        "timestamp,open,high,low,close,volume\n1700000000,500,505,498,502,10000\n",
        encoding="utf-8",
    )
    from_csv = load_bars_csv(csv_path, instrument="SPY", interval_ms=86_400_000)
    assert len(from_csv) == 1
    assert from_csv[0].close == 502.0


def test_fetch_eastmoney_klines_parses_fields_and_respects_close_time() -> None:
    payload = {
        "data": {
            "code": "510300",
            "klines": [
                "2026-12-25,3.950,3.970,3.980,3.940,1000000",
                "2026-12-28,3.970,3.971,3.985,3.964,1200000",
            ],
        }
    }
    # 设为 2026-12-28 14:00 CST（尚未收盘），应仅保留 12-25 一条
    now_ms = int(1_798_437_600_000)  # 2026-12-28 14:00:00+08:00 -> 06:00 UTC
    bars = fetch_eastmoney_klines(
        "1.510300",
        now_ms=now_ms,
        http_get=lambda _u, _t: json.dumps(payload).encode("utf-8"),
    )
    assert len(bars) == 1
    assert bars[0].instrument == "510300"
    assert bars[0].close == 3.970
    assert bars[0].high == 3.980
    assert bars[0].low == 3.940
    assert bars[0].event_ns < bars[0].available_ns
    feed = PointInTimeDataFeed(bars)
    assert len(feed.decision_times("510300")) == 1
