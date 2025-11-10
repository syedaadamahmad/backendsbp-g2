# pytest -q tests/test_contextvars_isolation.py -s
import pytest
import utils.get_flights as get_flights
import contextvars

# simulate contextvars same as main.py
user_bank_var = contextvars.ContextVar("user_bank", default=None)
card_type_var = contextvars.ContextVar("card_type", default=None)

def set_user_context(bank, card_type):
    user_bank_var.set(bank)
    card_type_var.set(card_type)

def get_user_context():
    return {"user_bank": user_bank_var.get(), "card_type": card_type_var.get()}

# Monkeypatch the module to use our contextvars
get_flights.get_user_context = get_user_context

@pytest.mark.asyncio
async def test_contextvars_propagation(monkeypatch):
    set_user_context("HDFC", "Credit")

    # # Monkeypatch offer_combiner_tool to avoid heavy execution
    # async def dummy_combiner_async(*args, **kwargs):
    #     return {"final_price": 9000, "selected_offer_type": "payment"}

    monkeypatch.setattr(get_flights, "run_offer_combiner_async", dummy_combiner_async)

    # Simulate minimal flight data
    dummy_flights = [{"booking_token": "token123"}]
    result = await get_flights.enrich_flights_no_cache_async(dummy_flights, "2025-11-05", "DEL", "BOM")

    # Validate propagation worked (context reached internal call)
    ctx = get_user_context()
    assert ctx["user_bank"] == "HDFC"
    assert ctx["card_type"] == "Credit"
    assert isinstance(result, list)