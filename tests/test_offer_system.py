"""
Test script for the complete offer retrieval and combo system.
Run this to validate all components before frontend integration.
"""

import sys
sys.path.append('.')

from utils.rag_multi_retriever import get_gift_coupons, get_payment_offers, get_general_offers
from utils.rag_combo_builder import build_offer_combo, format_combo_for_frontend

def test_retrievers():
    """Test all three retriever functions."""
    print("=" * 60)
    print("TEST 1: Gift Coupons Retrieval")
    print("=" * 60)
    
    result = get_gift_coupons("flight discount", k=5)
    print(f"Retrieved {result['count']} gift coupons")
    if result['offers']:
        print("Sample offer:", result['offers'][0]['title'])
    print()
    
    print("=" * 60)
    print("TEST 2: Payment Offers Retrieval")
    print("=" * 60)
    
    result = get_payment_offers("cashback", bank="HDFC", card_type="Credit Card", k=5)
    print(f"Retrieved {result['count']} payment offers for HDFC Credit Card")
    if result['offers']:
        print("Sample offer:", result['offers'][0]['title'])
    print()
    
    print("=" * 60)
    print("TEST 3: General Offers Retrieval (No Vector Index)")
    print("=" * 60)
    
    result = get_general_offers("domestic flight", k=5)
    print(f"Retrieved {result['count']} general offers")
    if result['offers']:
        print("Sample offer:", result['offers'][0]['title'])
    print()


def test_combo_builder():
    """Test combo building logic."""
    print("=" * 60)
    print("TEST 4: Combo Builder")
    print("=" * 60)
    
    # Mock offers
    payment_offers = [
        {
            "title": "HDFC 10% Cashback",
            "offer": "Get 10% cashback up to ₹1000",
            "discount_type": "percentage",
            "platform": "MakeMyTrip"
        }
    ]
    
    general_offers = [
        {
            "title": "Flat ₹500 Off",
            "offer": "Flat ₹500 off on domestic flights",
            "discount_type": "flat",
            "platform": "MakeMyTrip"
        }
    ]
    
    gift_coupons = [
        {
            "title": "₹300 Gift Voucher",
            "offer": "₹300 gift voucher on bookings above ₹5000",
            "discount_type": "flat",
            "platform": "Cleartrip"
        }
    ]
    
    base_price = 8000.0
    
    combo_data = build_offer_combo(payment_offers, general_offers, gift_coupons, base_price)
    
    print(f"Generated {len(combo_data['combos'])} combos")
    
    if combo_data['best_combo']:
        best = combo_data['best_combo']
        print(f"\nBest Combo: {best['type']}")
        print(f"Original Price: ₹{best['original_price']}")
        print(f"Final Price: ₹{best['final_price']}")
        print(f"Total Savings: ₹{best['total_savings']}")
        print(f"\nBreakdown:")
        for step in best['breakdown']:
            print(f"  - {step}")
    
    print("\n" + "=" * 60)
    print("Formatted Output:")
    print("=" * 60)
    print(format_combo_for_frontend(combo_data))
    print()


def test_orchestrator():
    """Test the orchestrator tool."""
    print("=" * 60)
    print("TEST 5: Offer Orchestrator Tool")
    print("=" * 60)
    
    from utils.offer_orchestrator_tool import offer_orchestrator_tool
    
    # Test general offers
    print("\n--- Test 5a: General Offers ---")
    result = offer_orchestrator_tool.invoke({
        "query": "flight offers",
        "offer_type": "general"
    })
    print(result[:300] + "...")
    
    # Test payment offers
    print("\n--- Test 5b: Payment Offers ---")
    result = offer_orchestrator_tool.invoke({
        "query": "cashback deals",
        "offer_type": "payment",
        "bank": "HDFC",
        "card_type": "Credit Card"
    })
    print(result[:300] + "...")
    
    # Test gift coupons
    print("\n--- Test 5c: Gift Coupons ---")
    result = offer_orchestrator_tool.invoke({
        "query": "gift vouchers",
        "offer_type": "gift"
    })
    print(result[:300] + "...")
    
    # Test combo
    print("\n--- Test 5d: Combo Creation ---")
    result = offer_orchestrator_tool.invoke({
        "query": "best combo",
        "offer_type": "combo",
        "bank": "HDFC",
        "card_type": "Credit Card",
        "base_price": 8500.0,
        "build_combo": True
    })
    print(result)
    print()


def run_all_tests():
    """Run all test suites."""
    try:
        test_retrievers()
        test_combo_builder()
        test_orchestrator()
        
        print("=" * 60)
        print("✅ ALL TESTS COMPLETED")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    run_all_tests()