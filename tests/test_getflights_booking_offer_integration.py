# tests/test_booking_offer_integration.py
# pytest -q tests/test_getflights_booking_offer_integration.py -q -s

import pytest
import asyncio
from utils import get_flights
from types import SimpleNamespace

@pytest.mark.asyncio
async def test_offer_engine_integration(monkeypatch):
    """
    Integration unit test:
    - monkeypatch fetch_booking_options_async to return deterministic booking_options
    - monkeypatch get_user_context to return HDFC/Credit
    - monkeypatch run_offer_combiner_async to return deterministic offer_result
    - call enrich_flights_no_cache_async with a single dummy flight
    - assert offer_engine and final_price_with_offers exist
    """

    async def fake_fetch_booking_options_async(booking_token, departure_date, departure_id, arrival_id):
        # Simulate the JSON structure your enrichment expects
        return {
            "selected_flights": [{"flights": [{"id": "FL1"}]}],
            "booking_options": [
                {
                    "book_with": "cleartrip",
                    "price": {"amount": 10000},
                }
            ]
        }

    async def fake_run_offer_combiner_async(base_price, user_bank, card_type, platform_name, flight_type):
        # Return a deterministic offer result as a dict (combo or single)
        return {
            "selected_offer_type": "payment",
            "base_price": float(base_price),
            "final_price": float(base_price) - 1500.0,
            "applied_offers": [{"type":"payment","id":"p1","title":"Flat 15% off"}],
            "reasoning": "mocked"
        }

    # monkeypatch network + user context + combiner
    monkeypatch.setattr("utils.get_flights.fetch_booking_options_async", fake_fetch_booking_options_async)
    monkeypatch.setattr("utils.get_flights.get_user_context", lambda: {"user_bank": "HDFC", "card_type": "Credit"})
    monkeypatch.setattr("utils.get_flights.run_offer_combiner_async", fake_run_offer_combiner_async)

    dummy_flights = [{"booking_token": "token123"}]
    results = await get_flights.enrich_flights_no_cache_async(
        dummy_flights, "2025-11-10", "DEL", "BOM"
    )

    assert isinstance(results, list) and len(results) == 1
    r = results[0]
    assert "offer_engine" in r
    assert "final_price_with_offers" in r
    # final price must match the mocked combiner result
    assert r["final_price_with_offers"] == pytest.approx(8500.0)
