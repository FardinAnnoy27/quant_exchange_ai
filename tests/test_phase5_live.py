import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from app.core.live_feed import (
    BybitBookState,
    CandleBuilder,
    LivePaperExchange,
    parse_binance_combined,
    parse_bybit_message,
)
from app.ui.main_window import QuantExchangeWindow


def test_binance_combined_parser():
    depth_msg = {
        "stream": "btcusdt@depth20@100ms",
        "data": {
            "E": 1700000000100,
            "bids": [["95000.10", "0.025"], ["95000.00", "0.000"]],
            "asks": [["95000.50", "0.010"], ["95001.00", "0.050"]],
        },
    }
    d, t = parse_binance_combined(depth_msg)
    assert t is None and d is not None
    assert d["bids"] == [(9500010, 25, 1)]
    assert d["asks"] == [(9500050, 10, 1), (9500100, 50, 1)]

    trade_msg = {
        "stream": "btcusdt@trade",
        "data": {"t": 99, "T": 1700000000200, "p": "95000.10", "q": "0.012", "m": True},
    }
    d2, t2 = parse_binance_combined(trade_msg)
    assert d2 is None and t2 is not None
    assert t2["taker_side"] == "ask"
    assert t2["price"] == 9500010
    assert t2["qty"] == 12


def test_bybit_snapshot_and_delta_parser():
    book = BybitBookState(depth=10)
    snap_msg = {
        "topic": "orderbook.50.BTCUSDT",
        "type": "snapshot",
        "ts": 1700000000000,
        "data": {"b": [["94000.00", "0.020"], ["93999.00", "0.030"]], "a": [["94001.00", "0.015"]]},
    }
    d, _ = parse_bybit_message(snap_msg, book)
    assert d is not None and len(d["bids"]) == 2
    delta_msg = {
        "topic": "orderbook.50.BTCUSDT",
        "type": "delta",
        "ts": 1700000000100,
        "data": {"b": [["94000.00", "0"]], "a": [["94000.50", "0.005"]]},
    }
    d2, _ = parse_bybit_message(delta_msg, book)
    assert d2 is not None
    assert d2["bids"] == [(9399900, 30, 1)]
    assert d2["asks"][0] == (9400050, 5, 1)


def test_live_paper_exchange_conservative_fills_and_kill_switch():
    ex = LivePaperExchange(maker_fee_bps=-1)
    ex.apply_depth(1_000_000_000, [(9500000, 20, 1)], [(9500100, 20, 1)])
    # Initially zero-beta $0 PnL
    assert abs(ex.net_pnl_dollars()) < 1e-9

    rec = ex.bot_submit_order(100, "bid", "limit", "post_only", 9500000, 10, "cancel_newest")
    assert rec["queued"] is True

    # Trade AT the bid should NOT fill conservatively
    ex.apply_trade({"trade_id": 1, "ts_ns": 1_100_000_000, "price": 9500000, "qty": 100, "taker_side": "ask"})
    assert ex.maker_fills == 0

    # Trade STRICTLY BELOW the bid MUST fill
    ex.apply_trade({"trade_id": 2, "ts_ns": 1_200_000_000, "price": 9499900, "qty": 50, "taker_side": "ask"})
    assert ex.maker_fills == 1
    assert ex.position == 10
    assert ex.net_fees_dollars < 0.0  # maker rebate credited

    # Kill switch halts & clears remaining resting orders
    ex.bot_submit_order(100, "ask", "limit", "post_only", 9500100, 5, "cancel_newest")
    assert ex.trigger_kill_switch() == 1
    assert ex.risk_status == "HALT"


def test_candle_builder_ohlcv():
    cb = CandleBuilder()
    cb.push_trade(1_100_000_000, 10000, 5)
    cb.push_trade(1_400_000_000, 10010, 3)
    cb.push_trade(1_800_000_000, 9995, 2)
    cb.push_trade(2_200_000_000, 10005, 4)
    cs = cb.as_tuples()
    assert len(cs) == 2
    assert cs[0][1:] == (10000, 10010, 9995, 9995, 10)
    assert cs[1][1:] == (10005, 10005, 10005, 10005, 4)


def test_hud_has_feed_switcher_offscreen():
    app = QApplication.instance() or QApplication([])
    win = QuantExchangeWindow(wal_path=None)
    win.show()
    win.worker.send_command("set_running", False)
    assert win.cmb_feed.count() == 2
    assert win.btn_flash.isEnabled() is True
    pix = win.grab()
    assert not pix.isNull()
    win.close()
    app.processEvents()