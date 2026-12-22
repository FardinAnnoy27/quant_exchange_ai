from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PyQt6.QtWidgets import QSizePolicy, QWidget

from app.core.config import (
    AMBER,
    AMBER_SOFT,
    BG_PANEL,
    BG_PANEL_ALT,
    BLUE_DEPTH,
    BLUE_FILL,
    BORDER_STRONG,
    BORDER_SUBTLE,
    CANDLE_BUCKET_NS,
    CRIMSON,
    CRIMSON_SOFT,
    CYAN,
    CYAN_SOFT,
    EMERALD,
    EMERALD_SOFT,
    GOLD_WARN,
    TEXT_DIM,
    TEXT_MUTED,
    TEXT_PRIMARY,
    VIOLET,
    mono_font,
    qcolor,
)
from app.core.metrics import format_dollars, format_price, format_sim_time


class HudPanel(QWidget):
    """Base dark rounded panel with crisp header strip."""

    def __init__(self, title: str, subtitle: str = "", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._title = title
        self._subtitle = subtitle
        self._snap: Optional[dict] = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    def set_snapshot(self, snap: dict) -> None:
        self._snap = snap
        self.update()

    def _draw_frame(self, p: QPainter, right_text: str = "", right_color: str = TEXT_MUTED) -> QRectF:
        w = float(self.width())
        h = float(self.height())
        p.fillRect(self.rect(), qcolor(BG_PANEL))

        border_pen = QPen(qcolor(BORDER_SUBTLE), 1.0)
        p.setPen(border_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 6.0, 6.0)

        header_h = 26.0
        p.fillRect(QRectF(1.0, 1.0, w - 2.0, header_h), qcolor(BG_PANEL_ALT))
        p.setPen(QPen(qcolor(BORDER_SUBTLE), 1.0))
        p.drawLine(QPointF(1.0, header_h), QPointF(w - 1.0, header_h))

        p.setFont(mono_font(8, bold=True))
        p.setPen(qcolor(TEXT_PRIMARY))
        p.drawText(
            QRectF(10.0, 1.0, w * 0.55, header_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._title,
        )

        if self._subtitle:
            fm = p.fontMetrics()
            tx = 10.0 + fm.horizontalAdvance(self._title) + 10.0
            p.setFont(mono_font(7))
            p.setPen(qcolor(TEXT_DIM))
            p.drawText(
                QRectF(tx, 1.0, max(20.0, w * 0.45), header_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                self._subtitle,
            )

        if right_text:
            p.setFont(mono_font(8, demi=True))
            p.setPen(qcolor(right_color))
            p.drawText(
                QRectF(w * 0.40, 1.0, w * 0.60 - 10.0, header_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                right_text,
            )

        return QRectF(8.0, header_h + 6.0, max(10.0, w - 16.0), max(10.0, h - header_h - 12.0))


class CandlePanel(HudPanel):
    """Live 1s OHLC candlesticks + volume + bot quote lines + fill arrows."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("PRICE / CANDLES", "1s OHLC · bot quotes + fills", parent)
        self.setMinimumSize(380, 250)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        snap = self._snap
        if not snap:
            self._draw_frame(p, "WAITING")
            return

        mid = int(snap["mid_price"])
        spread = snap.get("spread")
        sp_txt = f"MID {format_price(mid)}  SPR {spread if spread is not None else '-'}"
        body = self._draw_frame(p, sp_txt, CYAN)

        candles = snap.get("candles") or []
        if not candles:
            p.setFont(mono_font(9))
            p.setPen(qcolor(TEXT_DIM))
            p.drawText(body, Qt.AlignmentFlag.AlignCenter, "Building candles...")
            return

        right_axis_w = 72.0
        plot = QRectF(body.left(), body.top() + 4.0, body.width() - right_axis_w, body.height() - 22.0)
        vol_h = plot.height() * 0.16
        price_plot = QRectF(plot.left(), plot.top(), plot.width(), plot.height() - vol_h - 4.0)

        p_min = min(float(c[3]) for c in candles)
        p_max = max(float(c[2]) for c in candles)

        open_orders = snap.get("bot_open_orders") or []
        bot_bid = next((int(o["price"]) for o in open_orders if o["side"] == "bid"), None)
        bot_ask = next((int(o["price"]) for o in open_orders if o["side"] == "ask"), None)

        # Include nearby bot quotes so lines stay visible without distorting scale
        for q_px in (bot_bid, bot_ask):
            if q_px is not None and abs(q_px - mid) <= 60:
                p_min = min(p_min, float(q_px))
                p_max = max(p_max, float(q_px))

        span = max(8.0, p_max - p_min)
        p_min -= span * 0.10
        p_max += span * 0.10
        span = p_max - p_min

        def y_of(price: float) -> float:
            ratio = (price - p_min) / span
            return price_plot.bottom() - ratio * price_plot.height()

        # Grid lines + Y axis labels
        p.setFont(mono_font(7))
        for i in range(5):
            frac = i / 4.0
            y = price_plot.top() + frac * price_plot.height()
            px_val = int(round(p_max - frac * span))
            p.setPen(QPen(qcolor(BORDER_SUBTLE, 180), 1.0, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(price_plot.left(), y), QPointF(price_plot.right(), y))
            p.setPen(qcolor(TEXT_MUTED))
            p.drawText(
                QRectF(price_plot.right() + 6.0, y - 7.0, right_axis_w - 6.0, 14.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                format_price(px_val),
            )

        # Candles & volume
        n = len(candles)
        slot_w = price_plot.width() / max(24, n)
        body_w = max(3.0, min(11.0, slot_w * 0.62))
        max_vol = max(1, max(int(c[5]) for c in candles))
        start_x = price_plot.right() - n * slot_w

        bucket_to_x: Dict[int, float] = {}
        for idx, (bucket_ns, o_px, h_px, l_px, c_px, vol) in enumerate(candles):
            cx = start_x + idx * slot_w + slot_w * 0.5
            bucket_to_x[int(bucket_ns)] = cx
            bull = c_px >= o_px
            col = qcolor(EMERALD if bull else CRIMSON)

            # Volume bar
            vh = (float(vol) / float(max_vol)) * vol_h
            p.fillRect(
                QRectF(cx - body_w * 0.45, plot.bottom() - vh, body_w * 0.9, vh),
                qcolor(EMERALD if bull else CRIMSON, 75),
            )

            # Wick
            p.setPen(QPen(col, 1.2))
            p.drawLine(QPointF(cx, y_of(h_px)), QPointF(cx, y_of(l_px)))

            # Body
            y_o = y_of(o_px)
            y_c = y_of(c_px)
            top = min(y_o, y_c)
            bh = max(1.6, abs(y_c - y_o))
            p.fillRect(QRectF(cx - body_w * 0.5, top, body_w, bh), col)

        # Bot quote dashed horizontal lines + price pills
        for label, px_val, hex_col in (
            ("bot ask", bot_ask, AMBER),
            ("bot bid", bot_bid, CYAN),
        ):
            if px_val is None or not (p_min <= px_val <= p_max):
                continue
            yq = y_of(px_val)
            pen = QPen(qcolor(hex_col, 220), 1.2, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(price_plot.left(), yq), QPointF(price_plot.right(), yq))

            p.setFont(mono_font(7, bold=True))
            pill = QRectF(price_plot.right() + 3.0, yq - 8.0, right_axis_w - 3.0, 16.0)
            p.fillRect(pill, qcolor(hex_col, 230))
            p.setPen(qcolor(BG_PANEL))
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, format_price(px_val))

            p.setPen(qcolor(hex_col))
            p.drawText(
                QRectF(price_plot.left() + 4.0, yq - 14.0, 72.0, 12.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

        # Bot fill arrow markers on candles
        tape = snap.get("tape") or []
        for t in tape:
            if not t.get("is_bot_fill"):
                continue
            bucket = (int(t["timestamp_ns"]) // CANDLE_BUCKET_NS) * CANDLE_BUCKET_NS
            cx = bucket_to_x.get(bucket)
            if cx is None:
                continue
            px_val = float(t["price"])
            if not (p_min <= px_val <= p_max):
                continue
            role = str(t.get("bot_role") or "")
            taker_side = str(t.get("taker_side") or "bid")
            bot_bought = (taker_side == "ask") if role == "MAKER" else (taker_side == "bid")
            fy = y_of(px_val)
            tri = QPolygonF()
            if bot_bought:
                tri.append(QPointF(cx, fy - 5.0))
                tri.append(QPointF(cx - 4.0, fy + 2.0))
                tri.append(QPointF(cx + 4.0, fy + 2.0))
                p.setBrush(qcolor(CYAN))
            else:
                tri.append(QPointF(cx, fy + 5.0))
                tri.append(QPointF(cx - 4.0, fy - 2.0))
                tri.append(QPointF(cx + 4.0, fy - 2.0))
                p.setBrush(qcolor(AMBER))
            p.setPen(QPen(qcolor(BG_PANEL), 0.8))
            p.drawPolygon(tri)

        # Bottom time axis
        p.setFont(mono_font(7))
        p.setPen(qcolor(TEXT_DIM))
        t_first = format_sim_time(int(candles[0][0]))
        t_last = format_sim_time(int(candles[-1][0]))
        p.drawText(QRectF(price_plot.left(), body.bottom() - 16.0, 70.0, 14.0), Qt.AlignmentFlag.AlignLeft, t_first)
        p.drawText(QRectF(price_plot.right() - 70.0, body.bottom() - 16.0, 70.0, 14.0), Qt.AlignmentFlag.AlignRight, t_last)

        # Live Chaos watermark
        chaos = snap.get("active_chaos") or []
        if chaos:
            p.setFont(mono_font(8, bold=True))
            txt = "  ·  ".join(chaos)
            box = QRectF(price_plot.left() + 6.0, price_plot.top() + 4.0, min(260.0, price_plot.width() - 12.0), 18.0)
            p.fillRect(box, qcolor(CRIMSON_SOFT, 210))
            p.setPen(QPen(qcolor(CRIMSON, 180), 1.0))
            p.drawRect(box)
            p.setPen(qcolor(CRIMSON))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, txt)


class OrderBookLadderPanel(HudPanel):
    """L2 Order Book Ladder with cumulative depth bars & live FIFO queue-position bar."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("L2 ORDER BOOK", "queue priority", parent)
        self.setMinimumSize(250, 250)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        snap = self._snap
        if not snap:
            self._draw_frame(p, "EMPTY")
            return

        asks_raw = snap.get("asks") or []
        bids_raw = snap.get("bids") or []
        resting = int(snap.get("resting_orders", 0))
        body = self._draw_frame(p, f"{resting} resting", TEXT_MUTED)

        # Map bot resting orders by (side, price)
        bot_map: Dict[Tuple[str, int], dict] = {}
        for o in snap.get("bot_open_orders") or []:
            bot_map[(str(o["side"]), int(o["price"]))] = o

        levels_show = 8
        asks = list(reversed(asks_raw[:levels_show]))
        bids = list(bids_raw[:levels_show])

        max_qty = max(
            1,
            max([int(x[1]) for x in asks + bids] or [1]),
        )

        # Column header
        col_h = 16.0
        p.setFont(mono_font(7, demi=True))
        p.setPen(qcolor(TEXT_DIM))
        p.drawText(QRectF(body.left() + 4.0, body.top(), 72.0, col_h), Qt.AlignmentFlag.AlignLeft, "PRICE")
        p.drawText(QRectF(body.left() + 76.0, body.top(), 48.0, col_h), Qt.AlignmentFlag.AlignRight, "QTY")
        p.drawText(
            QRectF(body.left() + 130.0, body.top(), max(30.0, body.width() - 134.0), col_h),
            Qt.AlignmentFlag.AlignRight,
            "QUEUE / BOT",
        )

        avail_h = body.height() - col_h - 4.0
        spread_h = 22.0
        row_h = max(12.0, min(20.0, (avail_h - spread_h) / float(levels_show * 2)))
        y_cursor = body.top() + col_h + 2.0

        def draw_row(side: str, price: int, qty: int, cnt: int, y: float) -> None:
            is_ask = side == "ask"
            bar_col = qcolor(CRIMSON if is_ask else EMERALD, 48)
            txt_col = qcolor(CRIMSON if is_ask else EMERALD)
            frac = min(1.0, float(qty) / float(max_qty))
            bar_w = (body.width() - 4.0) * frac

            # Depth bar from right edge
            p.fillRect(QRectF(body.right() - bar_w - 2.0, y + 1.0, bar_w, row_h - 2.0), bar_col)

            bot_order = bot_map.get((side, price))
            if bot_order is not None:
                p.setPen(QPen(qcolor(CYAN, 170), 1.0))
                p.fillRect(QRectF(body.left() + 1.0, y + 1.0, body.width() - 2.0, row_h - 2.0), qcolor(CYAN_SOFT, 110))
                p.drawRect(QRectF(body.left() + 1.0, y + 1.0, body.width() - 2.0, row_h - 2.0))

            p.setFont(mono_font(8, bold=(bot_order is not None)))
            p.setPen(txt_col)
            p.drawText(
                QRectF(body.left() + 4.0, y, 72.0, row_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                format_price(price),
            )
            p.setPen(qcolor(TEXT_PRIMARY))
            p.drawText(
                QRectF(body.left() + 76.0, y, 48.0, row_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{qty}",
            )

            right_rect = QRectF(body.left() + 132.0, y, max(40.0, body.width() - 138.0), row_h)
            if bot_order is not None:
                ahead = int(bot_order["ahead_qty"])
                rem = int(bot_order["remaining_qty"])
                denom = max(1, ahead + rem)
                # Mini FIFO queue bar: amber ahead + cyan bot
                bar_area_w = min(56.0, right_rect.width() * 0.48)
                bx = right_rect.right() - bar_area_w
                by = y + row_h * 0.5 - 3.0
                ahead_w = bar_area_w * (ahead / float(denom))
                p.fillRect(QRectF(bx, by, bar_area_w, 6.0), qcolor(CYAN, 210))
                if ahead_w > 0.5:
                    p.fillRect(QRectF(bx, by, ahead_w, 6.0), qcolor(AMBER, 220))

                p.setFont(mono_font(7, bold=True))
                p.setPen(qcolor(CYAN))
                lbl = f"◄ {rem} (Q:{ahead})"
                p.drawText(
                    QRectF(right_rect.left(), y, max(10.0, right_rect.width() - bar_area_w - 4.0), row_h),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    lbl,
                )
            else:
                p.setFont(mono_font(7))
                p.setPen(qcolor(TEXT_DIM))
                p.drawText(
                    right_rect,
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    f"{cnt} ord",
                )

        # Pad asks at top so best ask hugs the spread row
        pad_asks = max(0, levels_show - len(asks))
        y_cursor += pad_asks * row_h
        for price, qty, cnt in asks:
            draw_row("ask", int(price), int(qty), int(cnt), y_cursor)
            y_cursor += row_h

        # Spread separator row
        spread_rect = QRectF(body.left() + 1.0, y_cursor + 1.0, body.width() - 2.0, spread_h - 2.0)
        p.fillRect(spread_rect, qcolor(BG_PANEL_ALT))
        p.setPen(QPen(qcolor(BORDER_STRONG), 1.0))
        p.drawRect(spread_rect)

        bb = snap.get("best_bid")
        ba = snap.get("best_ask")
        sp = snap.get("spread")
        mid = max(1, int(snap.get("mid_price", 10_000)))
        if sp is not None:
            bps = (sp / float(mid)) * 10_000.0
            sp_label = f"SPREAD  ${sp / 100.0:.2f}  ({bps:.1f} bps)"
        else:
            sp_label = "SPREAD  ---"
        p.setFont(mono_font(8, bold=True))
        p.setPen(qcolor(GOLD_WARN if (sp is not None and sp >= 6) else TEXT_PRIMARY))
        p.drawText(spread_rect, Qt.AlignmentFlag.AlignCenter, sp_label)
        y_cursor += spread_h

        for price, qty, cnt in bids:
            draw_row("bid", int(price), int(qty), int(cnt), y_cursor)
            y_cursor += row_h


class TradeTapePanel(HudPanel):
    """Real-time print tape with BOT MAKER / BOT TAKER highlights."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("TRADE TAPE", "live prints", parent)
        self.setMinimumSize(210, 250)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        snap = self._snap
        if not snap:
            self._draw_frame(p, "0 trades")
            return

        total_tr = int(snap.get("trade_count", 0))
        body = self._draw_frame(p, f"{total_tr:,} total", TEXT_MUTED)
        tape = snap.get("tape") or []

        col_h = 16.0
        p.setFont(mono_font(7, demi=True))
        p.setPen(qcolor(TEXT_DIM))
        p.drawText(QRectF(body.left() + 4.0, body.top(), 42.0, col_h), Qt.AlignmentFlag.AlignLeft, "TIME")
        p.drawText(QRectF(body.left() + 46.0, body.top(), 66.0, col_h), Qt.AlignmentFlag.AlignRight, "PRICE")
        p.drawText(QRectF(body.left() + 114.0, body.top(), 38.0, col_h), Qt.AlignmentFlag.AlignRight, "QTY")
        p.drawText(
            QRectF(body.left() + 156.0, body.top(), max(20.0, body.width() - 160.0), col_h),
            Qt.AlignmentFlag.AlignRight,
            "TAG",
        )

        row_h = 16.0
        max_rows = max(1, int((body.height() - col_h - 4.0) / row_h))
        y = body.top() + col_h + 2.0

        for t in tape[:max_rows]:
            is_bot = bool(t.get("is_bot_fill"))
            is_buy = str(t.get("taker_side")) == "bid"
            if is_bot:
                p.fillRect(QRectF(body.left(), y, body.width(), row_h - 1.0), qcolor(CYAN_SOFT, 165))
                p.fillRect(QRectF(body.left(), y, 3.0, row_h - 1.0), qcolor(CYAN))

            p.setFont(mono_font(7))
            p.setPen(qcolor(TEXT_DIM))
            p.drawText(
                QRectF(body.left() + 4.0, y, 42.0, row_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                format_sim_time(int(t["timestamp_ns"]))[-5:],
            )

            p.setFont(mono_font(8, bold=is_bot))
            p.setPen(qcolor(EMERALD if is_buy else CRIMSON))
            p.drawText(
                QRectF(body.left() + 46.0, y, 66.0, row_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                format_price(int(t["price"])),
            )

            p.setPen(qcolor(TEXT_PRIMARY))
            p.drawText(
                QRectF(body.left() + 114.0, y, 38.0, row_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                str(t["qty"]),
            )

            tag_rect = QRectF(body.left() + 156.0, y, max(20.0, body.width() - 160.0), row_h)
            p.setFont(mono_font(7, bold=is_bot))
            if is_bot:
                role = str(t.get("bot_role") or "BOT")
                short = "BOT M" if role == "MAKER" else ("BOT T" if role == "TAKER" else "BOT*")
                p.setPen(qcolor(CYAN))
                p.drawText(tag_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, short)
            else:
                p.setPen(qcolor(TEXT_DIM))
                p.drawText(tag_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "B" if is_buy else "S")
            y += row_h


class DepthPanel(HudPanel):
    """Cumulative L2 Market Depth curve (blue bid vs amber ask)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("MARKET DEPTH", "cumulative L2", parent)
        self.setMinimumSize(260, 180)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        snap = self._snap
        if not snap:
            self._draw_frame(p, "---")
            return

        bids = snap.get("bids") or []
        asks = snap.get("asks") or []
        bid_tot = sum(int(q) for _, q, _ in bids)
        ask_tot = sum(int(q) for _, q, _ in asks)
        imb = ((bid_tot - ask_tot) / float(bid_tot + ask_tot)) if (bid_tot + ask_tot) > 0 else 0.0
        body = self._draw_frame(
            p,
            f"BID {bid_tot}  ASK {ask_tot}  IMB {imb:+.2f}",
            EMERALD if imb >= 0 else CRIMSON,
        )

        if not bids or not asks:
            p.setFont(mono_font(9))
            p.setPen(qcolor(TEXT_DIM))
            p.drawText(body, Qt.AlignmentFlag.AlignCenter, "Insufficient depth")
            return

        plot = QRectF(body.left() + 6.0, body.top() + 8.0, body.width() - 12.0, body.height() - 28.0)

        # Build cumulative curves outward from mid
        bid_pts: List[Tuple[int, float]] = []
        cum = 0.0
        for px, q, _ in bids:
            cum += float(q)
            bid_pts.append((int(px), cum))
        bid_pts.sort(key=lambda x: x[0])

        ask_pts: List[Tuple[int, float]] = []
        cum = 0.0
        for px, q, _ in asks:
            cum += float(q)
            ask_pts.append((int(px), cum))
        ask_pts.sort(key=lambda x: x[0])

        p_min = float(bid_pts[0][0])
        p_max = float(ask_pts[-1][0])
        p_span = max(4.0, p_max - p_min)
        max_cum = max(10.0, max(bid_pts[0][1], ask_pts[-1][1]) * 1.12)

        def x_of(px: float) -> float:
            return plot.left() + ((px - p_min) / p_span) * plot.width()

        def y_of(v: float) -> float:
            return plot.bottom() - (v / max_cum) * plot.height()

        # Subtle grid
        for i in range(4):
            y = plot.top() + (i / 3.0) * plot.height()
            p.setPen(QPen(qcolor(BORDER_SUBTLE, 160), 1.0, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))

        # Bid step curve (blue)
        bid_line = QPainterPath()
        bid_fill = QPainterPath()
        bid_fill.moveTo(x_of(bid_pts[0][0]), plot.bottom())
        bid_line.moveTo(x_of(bid_pts[0][0]), y_of(bid_pts[0][1]))
        bid_fill.lineTo(x_of(bid_pts[0][0]), y_of(bid_pts[0][1]))
        for i in range(1, len(bid_pts)):
            px, v = bid_pts[i]
            prev_v = bid_pts[i - 1][1]
            bid_line.lineTo(x_of(px), y_of(prev_v))
            bid_line.lineTo(x_of(px), y_of(v))
            bid_fill.lineTo(x_of(px), y_of(prev_v))
            bid_fill.lineTo(x_of(px), y_of(v))
        bid_fill.lineTo(x_of(bid_pts[-1][0]), plot.bottom())
        bid_fill.closeSubpath()

        b_grad = QLinearGradient(0, plot.top(), 0, plot.bottom())
        b_grad.setColorAt(0.0, qcolor(BLUE_DEPTH, 120))
        b_grad.setColorAt(1.0, qcolor(BLUE_FILL, 30))
        p.fillPath(bid_fill, QBrush(b_grad))
        p.setPen(QPen(qcolor(BLUE_DEPTH), 1.8))
        p.drawPath(bid_line)

        # Ask step curve (amber)
        ask_line = QPainterPath()
        ask_fill = QPainterPath()
        ask_fill.moveTo(x_of(ask_pts[0][0]), plot.bottom())
        ask_line.moveTo(x_of(ask_pts[0][0]), y_of(ask_pts[0][1]))
        ask_fill.lineTo(x_of(ask_pts[0][0]), y_of(ask_pts[0][1]))
        for i in range(1, len(ask_pts)):
            px, v = ask_pts[i]
            prev_v = ask_pts[i - 1][1]
            ask_line.lineTo(x_of(px), y_of(prev_v))
            ask_line.lineTo(x_of(px), y_of(v))
            ask_fill.lineTo(x_of(px), y_of(prev_v))
            ask_fill.lineTo(x_of(px), y_of(v))
        ask_fill.lineTo(x_of(ask_pts[-1][0]), plot.bottom())
        ask_fill.closeSubpath()

        a_grad = QLinearGradient(0, plot.top(), 0, plot.bottom())
        a_grad.setColorAt(0.0, qcolor(AMBER, 120))
        a_grad.setColorAt(1.0, qcolor(AMBER_SOFT, 30))
        p.fillPath(ask_fill, QBrush(a_grad))
        p.setPen(QPen(qcolor(AMBER), 1.8))
        p.drawPath(ask_line)

        # Mid dashed pin
        xm = x_of(float(snap["mid_price"]))
        p.setPen(QPen(qcolor(TEXT_MUTED, 160), 1.0, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(xm, plot.top()), QPointF(xm, plot.bottom()))

        # Bot resting pins
        for o in snap.get("bot_open_orders") or []:
            px = float(o["price"])
            if p_min <= px <= p_max:
                xo = x_of(px)
                col = CYAN if o["side"] == "bid" else GOLD_WARN
                p.setPen(QPen(qcolor(col, 220), 1.2, Qt.PenStyle.DotLine))
                p.drawLine(QPointF(xo, plot.top()), QPointF(xo, plot.bottom()))

        # X axis labels
        p.setFont(mono_font(7))
        p.setPen(qcolor(TEXT_DIM))
        p.drawText(QRectF(plot.left(), plot.bottom() + 4.0, 78.0, 14.0), Qt.AlignmentFlag.AlignLeft, format_price(int(p_min)))
        p.drawText(QRectF(plot.center().x() - 40.0, plot.bottom() + 4.0, 80.0, 14.0), Qt.AlignmentFlag.AlignCenter, format_price(int(snap["mid_price"])))
        p.drawText(QRectF(plot.right() - 78.0, plot.bottom() + 4.0, 78.0, 14.0), Qt.AlignmentFlag.AlignRight, format_price(int(p_max)))


class PnLPanel(HudPanel):
    """Bot Net PnL curve + live inventory bar strip + key execution KPIs."""

    def __init__(self, max_position: int = 150, parent: Optional[QWidget] = None) -> None:
        super().__init__("BOT PnL & INVENTORY", "net after fees", parent)
        self._max_position = max_position
        self.setMinimumSize(260, 180)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        snap = self._snap
        bs = (snap or {}).get("bot_stats")
        if not snap or not bs:
            self._draw_frame(p, "$0.00")
            return

        pnl = float(bs["net_pnl_dollars"])
        pos = int(bs["position"])
        fills = int(bs["total_fills"])
        fees = float(bs["net_fees_dollars"])
        ex_rebate = pnl + fees
        col_hex = EMERALD if pnl >= 0 else CRIMSON
        body = self._draw_frame(p, f"NET {format_dollars(pnl, signed=True)}", col_hex)

        # Explicit PnL decomposition strip: Trading (ex-fee) vs Rebate/Fees vs Fills
        kpi_h = 20.0
        p.setFont(mono_font(7, demi=True))
        kpis = [
            ("TRD", f"{ex_rebate:+.2f}", EMERALD if ex_rebate >= 0 else CRIMSON),
            ("REB" if fees <= 0 else "FEE", f"{-fees:+.2f}", EMERALD if fees <= 0 else CRIMSON),
            ("FLS", f"{fills} ({bs['maker_fills']}M/{bs['taker_fills']}T)", TEXT_PRIMARY),
        ]
        seg_w = body.width() / 3.0
        for i, (k, v, c_hex) in enumerate(kpis):
            rx = body.left() + i * seg_w
            p.setPen(qcolor(TEXT_DIM))
            p.drawText(QRectF(rx + 2.0, body.top(), 28.0, kpi_h), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, k)
            p.setPen(qcolor(c_hex))
            p.drawText(
                QRectF(rx + 28.0, body.top(), max(20.0, seg_w - 30.0), kpi_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                v,
            )

        hist = bs.get("equity_history") or []
        chart_top = body.top() + kpi_h + 4.0
        inv_h = 26.0
        pnl_plot = QRectF(body.left() + 4.0, chart_top, body.width() - 8.0, max(30.0, body.height() - kpi_h - inv_h - 14.0))
        inv_plot = QRectF(body.left() + 4.0, pnl_plot.bottom() + 6.0, body.width() - 8.0, inv_h)

        # PnL curve
        vals = [float(pt[1]) for pt in hist] or [0.0]
        v_min = min(-10.0, min(vals))
        v_max = max(10.0, max(vals))
        v_span = max(20.0, v_max - v_min)
        v_min -= v_span * 0.12
        v_max += v_span * 0.12
        v_span = v_max - v_min

        def y_pnl(v: float) -> float:
            return pnl_plot.bottom() - ((v - v_min) / v_span) * pnl_plot.height()

        # Zero line
        y0 = y_pnl(0.0)
        p.setPen(QPen(qcolor(TEXT_DIM, 180), 1.0, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(pnl_plot.left(), y0), QPointF(pnl_plot.right(), y0))

        if len(vals) >= 2:
            line = QPainterPath()
            fill = QPainterPath()
            for i, v in enumerate(vals):
                x = pnl_plot.left() + (i / float(len(vals) - 1)) * pnl_plot.width()
                y = y_pnl(v)
                if i == 0:
                    line.moveTo(x, y)
                    fill.moveTo(x, y0)
                    fill.lineTo(x, y)
                else:
                    line.lineTo(x, y)
                    fill.lineTo(x, y)
            fill.lineTo(pnl_plot.right(), y0)
            fill.closeSubpath()

            p.fillPath(fill, qcolor(col_hex, 42))
            p.setPen(QPen(qcolor(col_hex), 1.8))
            p.drawPath(line)

        # Inventory mini bar gauge
        p.fillRect(inv_plot, qcolor(BG_PANEL_ALT))
        p.setPen(QPen(qcolor(BORDER_SUBTLE), 1.0))
        p.drawRect(inv_plot)
        mid_x = inv_plot.center().x()
        p.setPen(QPen(qcolor(TEXT_DIM), 1.0))
        p.drawLine(QPointF(mid_x, inv_plot.top()), QPointF(mid_x, inv_plot.bottom()))

        ratio = max(-1.0, min(1.0, pos / float(max(1, self._max_position))))
        bw = abs(ratio) * (inv_plot.width() * 0.48)
        bar_col = qcolor(CYAN if abs(ratio) < 0.7 else GOLD_WARN, 210)
        if ratio >= 0:
            p.fillRect(QRectF(mid_x, inv_plot.top() + 5.0, bw, inv_plot.height() - 10.0), bar_col)
        else:
            p.fillRect(QRectF(mid_x - bw, inv_plot.top() + 5.0, bw, inv_plot.height() - 10.0), bar_col)

        p.setFont(mono_font(7))
        p.setPen(qcolor(TEXT_DIM))
        p.drawText(QRectF(inv_plot.left() + 4.0, inv_plot.top(), 46.0, inv_plot.height()), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, f"-{self._max_position}")
        p.drawText(QRectF(inv_plot.right() - 50.0, inv_plot.top(), 46.0, inv_plot.height()), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"+{self._max_position}")
        pill_w = 78.0
        pill = QRectF(mid_x - pill_w * 0.5, inv_plot.top() + 3.0, pill_w, inv_plot.height() - 6.0)
        p.fillRect(pill, qcolor(BG_PANEL, 232))
        p.setPen(QPen(qcolor(BORDER_STRONG), 1.0))
        p.drawRoundedRect(pill, 3.0, 3.0)
        p.setFont(mono_font(7, bold=True))
        p.setPen(qcolor(TEXT_PRIMARY))
        p.drawText(pill, Qt.AlignmentFlag.AlignCenter, f"INV {pos:+d}")


class LatencyHistPanel(HudPanel):
    """7-bucket microsecond match latency histogram."""

    LABELS = ["<.5", ".5-1", "1-2", "2-5", "5-10", "10-25", "25+"]

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("ENGINE LATENCY", "µs match dist", parent)
        self.setMinimumSize(220, 96)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        snap = self._snap
        lat = (snap or {}).get("latency")
        if not lat:
            self._draw_frame(p, "---")
            return

        p50 = float(lat["p50_us"])
        p99 = float(lat["p99_us"])
        body = self._draw_frame(p, f"p50 {p50:.2f}  p99 {p99:.2f} µs", EMERALD if p99 < 15.0 else GOLD_WARN)

        buckets = list(lat.get("buckets") or [0] * 7)
        max_b = max(1, max(buckets))
        plot = QRectF(body.left() + 4.0, body.top() + 6.0, body.width() - 8.0, body.height() - 22.0)
        slot_w = plot.width() / 7.0

        for i, val in enumerate(buckets):
            bh = (float(val) / float(max_b)) * plot.height()
            col_hex = EMERALD if i <= 2 else (CYAN if i == 3 else (GOLD_WARN if i <= 5 else CRIMSON))
            rx = plot.left() + i * slot_w + 4.0
            rw = max(6.0, slot_w - 8.0)
            p.fillRect(QRectF(rx, plot.bottom() - bh, rw, max(1.0, bh)), qcolor(col_hex, 210))
            p.setFont(mono_font(6))
            p.setPen(qcolor(TEXT_DIM))
            p.drawText(
                QRectF(plot.left() + i * slot_w, plot.bottom() + 2.0, slot_w, 14.0),
                Qt.AlignmentFlag.AlignCenter,
                self.LABELS[i],
            )


class DecisionTracePanel(HudPanel):
    """Live Strategy & Risk telemetry trace (real working replacement for static code box)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("STRATEGY & RISK TRACE", "live telemetry", parent)
        self.setMinimumSize(220, 96)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        snap = self._snap
        if not snap:
            self._draw_frame(p, "IDLE")
            return

        strat = snap.get("strategy") or {}
        obi = float(strat.get("obi") or 0.0)
        skew = float(strat.get("skew_ticks") or 0.0)
        model_lbl = str(strat.get("model_name") or "BOT")
        alpha = strat.get("alpha")
        hdr_right = (
            f"{model_lbl} · α {alpha:+.2f}" if isinstance(alpha, (int, float)) else f"{model_lbl} · SKW {skew:+.1f}"
        )
        body = self._draw_frame(p, hdr_right, CYAN)

        probs = strat.get("probs")
        defense = str(strat.get("defense") or "")
        infer_us = strat.get("infer_us")
        mp = strat.get("micro_price")
        mp_txt = f"{mp / 100.0:.2f}" if isinstance(mp, (int, float)) else "---"
        if probs is not None:
            sig_line = f"P↓{probs[0]:.2f} ={probs[1]:.2f} ↑{probs[2]:.2f}  {infer_us:.0f}µs  {defense}"
            sig_col = GOLD_WARN if ("PULL" in defense or "WIDEN" in defense) else CYAN
        else:
            sigma = float(strat.get("sigma") or 0.0)
            sig_line = f"mp={mp_txt} obi={obi:+.2f} σ={sigma:.1f} {defense}"
            sig_col = CYAN
        p.setFont(mono_font(7, bold=True))
        p.setPen(qcolor(sig_col))
        p.drawText(
            QRectF(body.left() + 4.0, body.top(), body.width() - 8.0, 14.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            sig_line[:48],
        )

        note = str(strat.get("note") or "")
        p.setFont(mono_font(7))
        p.setPen(qcolor(TEXT_MUTED))
        p.drawText(
            QRectF(body.left() + 4.0, body.top() + 14.0, body.width() - 8.0, 13.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            (f"[{strat['domain_note']}] {note}" if strat.get("domain_note") else f"cmd: {note}")[:48],
        )

        # Recent bot trace events
        bs = snap.get("bot_stats") or {}
        trace = list(reversed(bs.get("trace") or []))
        row_h = 12.5
        y = body.top() + 29.0
        max_rows = max(1, int((body.bottom() - y) / row_h))
        p.setFont(mono_font(7))

        for ts, tag, msg in trace[:max_rows]:
            if tag == "HALT":
                c_hex = CRIMSON
            elif tag in ("RISK", "REJ"):
                c_hex = GOLD_WARN
            elif tag == "FILL":
                c_hex = EMERALD
            else:
                c_hex = CYAN
            line = f"{format_sim_time(int(ts))[-5:]} [{tag:<4}] {msg}"
            p.setPen(qcolor(c_hex))
            p.drawText(
                QRectF(body.left() + 4.0, y, body.width() - 8.0, row_h),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                line[:46],
            )
            y += row_h