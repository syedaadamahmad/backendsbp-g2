# test_orchestrator_update.py
from utils.offer_orchestrator_tool import offer_orchestrator_tool

# Test 1: General offers with platform
result = offer_orchestrator_tool.invoke({
    "query": "flight offers",
    "offer_type": "general",
    "platform": "makemytrip"
})
print("General offers (MakeMyTrip):", result)

# Test 2: Payment offers with platform
result = offer_orchestrator_tool.invoke({
    "query": "flight offers",
    "offer_type": "payment",
    "platform": "cleartrip",
    "bank": "HDFC",
    "card_type": "Credit Card"
})
print("Payment offers (Cleartrip + HDFC):", result)

# Test 3: Without platform (backward compatibility)
result = offer_orchestrator_tool.invoke({
    "query": "flight offers",
    "offer_type": "general"
})
print("General offers (all platforms):", result)