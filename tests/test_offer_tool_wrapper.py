# tests/test_offer_tool_wrapper.py
# pytest -q tests/test_offer_tool_wrapper.py
from utils.rag_offer_tool import offer_combiner_tool

def test_offer_tool_structure():
    result = offer_combiner_tool.invoke({
        "base_price": 10000.0,
        "user_bank": "HDFC",
        "card_type": "Credit",
        "platform": "cleartrip",
        "flight_type": "domestic",
        "query_text": None,
    })

    assert isinstance(result, dict)
    assert "selected_offer_type" in result
    assert "final_price" in result
    assert "base_price" in result
