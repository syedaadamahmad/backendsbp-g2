# tests/test_combiner_core.py
"""
Run with: pytest -q tests/test_combiner_core.py
"""
from decimal import Decimal
from utils.rag_offer_combiner import (
    parse_offer_text_cached,
    compute_discount_amount,
    apply_offer,
    combine_offers_try_both,
    is_offer_valid,
)
from datetime import datetime, timedelta, UTC


def test_parse_offer_text_variants():
    txt = "Flat 15% off up to ₹1500 on orders above ₹5000"
    percent, flat, min_txn, cap, raw = parse_offer_text_cached(txt)
    assert percent == 15.0
    assert cap == Decimal("1500")
    assert min_txn == Decimal("5000")
    assert "15%" in raw


def test_compute_discount_amount_percentage_capped():
    parsed = (15.0, None, None, Decimal("1000"), "15% off up to ₹1000")
    price = Decimal("10000")
    disc = compute_discount_amount(parsed, price)
    assert disc == Decimal("1000.00")  # capped


def test_apply_offer_flat_value():
    offer_doc = {"_id": "x", "title": "Flat ₹500 off", "offer": "FLAT ₹500 OFF"}
    final, br = apply_offer(Decimal("8000"), offer_doc)
    assert br["discount_amount"] == 500.0
    assert float(final) == 7500.0


def test_combine_offers_best_order_selection():
    a = {"_id": "a", "title": "10% off", "offer": "10% off"}
    b = {"_id": "b", "title": "₹500 off", "offer": "₹500 off"}
    res = combine_offers_try_both(Decimal("10000"), a, b)
    assert res["combinable"] is True
    assert isinstance(res["best_final_price"], float)
    assert "->" in res["best_order"]


def test_expiry_date_validation():
    """Ensure empty expiry is invalid and future expiry is valid."""
    expired_offer = {"expiry_date": "", "offer": "10% off", "platform": "yatra"}
    valid_offer = {
        # timezone-aware UTC datetime, consistent with rag_offer_combiner._now_utc()
        "expiry_date": (datetime.now(UTC) + timedelta(days=5)).strftime("%Y-%m-%d"),
        "offer": "10% off",
        "platform": "yatra",
    }
    base_price = Decimal("10000")
    assert not is_offer_valid(expired_offer, base_price, None, None, "yatra", "domestic")
    assert is_offer_valid(valid_offer, base_price, None, None, "yatra", "domestic")
