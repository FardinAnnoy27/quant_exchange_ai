from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from app.bots.avellaneda_stoikov import AvellanedaStoikovMM
from app.bots.base import BaseMarketMaker
from app.bots.naive_mm import NaiveFixedMM
from app.bots.onnx_ai_mm import OnnxAiMM
from app.core.config import BOT_ACCOUNT_ID, BOT_MAX_POSITION

BOT_TIERS: Tuple[Tuple[str, str], ...] = (
    ("onnx_ai", "AI (ONNX)"),
    ("avellaneda_stoikov", "A-S MM"),
    ("naive", "NAIVE MM"),
)


def create_bot(
    tier: str,
    account_id: int = BOT_ACCOUNT_ID,
    order_qty: int = 8,
    max_position: int = BOT_MAX_POSITION,
    model_path: Optional[str | Path] = None,
) -> BaseMarketMaker:
    key = tier.lower().strip()
    if key == "naive":
        return NaiveFixedMM(
            account_id=account_id,
            order_qty=order_qty,
            max_position=max_position,
        )
    if key in ("avellaneda_stoikov", "as", "a-s"):
        return AvellanedaStoikovMM(
            account_id=account_id,
            order_qty=order_qty,
            max_position=max_position,
        )
    if key in ("onnx_ai", "ai", "onnx"):
        return OnnxAiMM(
            account_id=account_id,
            order_qty=order_qty,
            max_position=max_position,
            model_path=model_path,
        )
    raise ValueError(f"Unknown bot tier: {tier}")