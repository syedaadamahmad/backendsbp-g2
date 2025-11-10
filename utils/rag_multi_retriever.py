"""
ENHANCED rag_multi_retriever.py - PATCH FOR YOUR EXISTING SYSTEM

This EXTENDS your existing retriever with:
1. offer_type filtering
2. Better expiry date handling
3. Unified combo support

PRESERVES:
- AWS Bedrock embeddings (1024-dim)
- LangChain MongoDB integration
- Your existing collection structure
"""

import os
from datetime import datetime
from typing import List, Dict, Optional
from dotenv import load_dotenv
from utils import mongoDB
from langchain_aws import BedrockEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch

load_dotenv()

# Initialize embeddings once (YOUR EXISTING CODE)
embeddings = BedrockEmbeddings(
    model_id=os.getenv("EMBEDDING_MODEL_ID"),
    region_name=os.getenv("AWS_DEFAULT_REGION"),
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)


# ============================================================================
# ENHANCED RETRIEVAL FUNCTIONS
# ============================================================================

def get_gift_coupons_enhanced(
    query: str,
    platform: Optional[str] = None,
    flight_type: str = "domestic",
    k: int = 10,
    threshold: float = 0.75
) -> Dict:
    """
    ENHANCED gift coupon retrieval with platform filtering.
    
    New params:
        platform: Filter by booking platform (e.g., "makemytrip")
        flight_type: "domestic" or "international"
    """
    try:
        mongo_client = mongoDB.get_mongo_client()
        collection = mongoDB.get_collection(mongo_client, "gift_coupons")
        
        if collection is None:
            return {"offers": [], "count": 0, "error": "Collection not found"}
        
        # Build pre-filter
        today = datetime.utcnow().strftime("%Y-%m-%d")
        pre_filter = {
            "$and": [
                {"offer_type": "gc"},  # NEW: Filter by offer type
                {"$or": [
                    {"expiry_date": {"$gte": today}},
                    {"expiry_date": {"$exists": False}},
                    {"expiry_date": ""}
                ]},
                {"$or": [
                    {"flight_type": flight_type},
                    {"flight_type": "both"},
                    {"flight_type": {"$exists": False}}
                ]}
            ]
        }
        
        # Add platform filter if specified
        if platform:
            pre_filter["$and"].append({
                "$or": [
                    {"platform": {"$regex": platform, "$options": "i"}},
                    {"platform": {"$exists": False}}
                ]
            })
        
        vector_store = MongoDBAtlasVectorSearch(
            embedding=embeddings,
            collection=collection,
            index_name="vector_index",
        )
        
        retriever = vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": k,
                "score_threshold": threshold,
                "pre_filter": pre_filter  # Apply MongoDB filter before vector search
            }
        )
        
        docs = retriever.invoke(query)
        
        offers = []
        for doc in docs:
            offer_data = {
                "offer_id": str(doc.metadata.get("_id", "")),
                "platform": doc.metadata.get("platform", ""),
                "title": doc.metadata.get("title", ""),
                "offer": doc.metadata.get("offer", ""),
                "coupon_code": doc.metadata.get("coupon_code", ""),
                "url": doc.metadata.get("url", ""),
                "expiry_date": doc.metadata.get("expiry_date", ""),
                "flight_type": doc.metadata.get("flight_type", ""),
                "discount_type": "flat",
                "offer_type": "gc"
            }
            offers.append(offer_data)
        
        print(f"✅ [GIFT_COUPONS_ENHANCED] Retrieved {len(offers)} offers")
        return {"offers": offers, "count": len(offers)}
    
    except Exception as e:
        print(f"❌ [GIFT_COUPONS_ENHANCED] Error: {e}")
        return {"offers": [], "count": 0, "error": str(e)}


def get_payment_offers_enhanced(
    query: str,
    bank: str,
    card_type: str,
    platform: Optional[str] = None,
    flight_type: str = "domestic",
    k: int = 10,
    threshold: float = 0.75
) -> Dict:
    """
    ENHANCED payment offer retrieval with platform filtering.
    
    New params:
        platform: Filter by booking platform
        flight_type: "domestic" or "international"
    """
    try:
        mongo_client = mongoDB.get_mongo_client()
        collection = mongoDB.get_collection(mongo_client, "payment_offers")
        
        if collection is None:
            return {"offers": [], "count": 0, "error": "Collection not found"}
        
        # Build pre-filter
        today = datetime.utcnow().strftime("%Y-%m-%d")
        pre_filter = {
            "$and": [
                {"offer_type": "po"},  # NEW: Filter by offer type
                {"bank": {"$regex": bank, "$options": "i"}},
                {"payment_mode": {"$regex": card_type, "$options": "i"}},
                {"$or": [
                    {"expiry_date": {"$gte": today}},
                    {"expiry_date": {"$exists": False}},
                    {"expiry_date": ""}
                ]},
                {"$or": [
                    {"flight_type": flight_type},
                    {"flight_type": "both"},
                    {"flight_type": {"$exists": False}}
                ]}
            ]
        }
        
        # Add platform filter if specified
        if platform:
            pre_filter["$and"].append({
                "$or": [
                    {"platform": {"$regex": platform, "$options": "i"}},
                    {"platform": {"$exists": False}}
                ]
            })
        
        vector_store = MongoDBAtlasVectorSearch(
            embedding=embeddings,
            collection=collection,
            index_name="vector_index",
        )
        
        retriever = vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={
                "k": k,
                "score_threshold": threshold,
                "pre_filter": pre_filter
            }
        )
        
        docs = retriever.invoke(query)
        
        offers = []
        for doc in docs:
            offer_data = {
                "offer_id": str(doc.metadata.get("_id", "")),
                "platform": doc.metadata.get("platform", ""),
                "title": doc.metadata.get("title", ""),
                "offer": doc.metadata.get("offer", ""),
                "coupon_code": doc.metadata.get("coupon_code", ""),
                "bank": doc.metadata.get("bank", ""),
                "card_type": doc.metadata.get("payment_mode", ""),
                "url": doc.metadata.get("url", ""),
                "expiry_date": doc.metadata.get("expiry_date", ""),
                "flight_type": doc.metadata.get("flight_type", ""),
                "emi": doc.metadata.get("emi", 0),
                "discount_type": "percentage",
                "offer_type": "po"
            }
            offers.append(offer_data)
        
        print(f"✅ [PAYMENT_OFFERS_ENHANCED] Retrieved {len(offers)} offers for {bank} {card_type}")
        return {"offers": offers, "count": len(offers)}
    
    except Exception as e:
        print(f"❌ [PAYMENT_OFFERS_ENHANCED] Error: {e}")
        return {"offers": [], "count": 0, "error": str(e)}


def get_general_offers_enhanced(
    query: str,
    platform: Optional[str] = None,
    flight_type: str = "domestic",
    k: int = 10
) -> Dict:
    """
    ENHANCED general offer retrieval with offer_type filtering.
    
    New params:
        platform: Filter by booking platform
        flight_type: "domestic" or "international"
    """
    try:
        mongo_client = mongoDB.get_mongo_client()
        collection = mongoDB.get_collection(mongo_client, "general_offers")
        
        if collection is None:
            return {"offers": [], "count": 0, "error": "Collection not found"}
        
        # Build query
        today = datetime.utcnow().strftime("%Y-%m-%d")
        
        match_conditions = [
            {"offer_type": "go"},  # NEW: Filter by offer type
            {"$or": [
                {"offer": {"$regex": query, "$options": "i"}},
                {"title": {"$regex": query, "$options": "i"}},
                {"platform": {"$regex": query, "$options": "i"}}
            ]},
            {"$or": [
                {"expiry_date": {"$gte": today}},
                {"expiry_date": {"$exists": False}},
                {"expiry_date": ""}
            ]},
            {"$or": [
                {"flight_type": flight_type},
                {"flight_type": "both"},
                {"flight_type": {"$exists": False}}
            ]}
        ]
        
        # Add platform filter if specified
        if platform:
            match_conditions.append({
                "$or": [
                    {"platform": {"$regex": platform, "$options": "i"}},
                    {"platform": {"$exists": False}}
                ]
            })
        
        pipeline = [
            {"$match": {"$and": match_conditions}},
            {"$limit": k}
        ]
        
        docs = list(collection.aggregate(pipeline))
        
        offers = []
        for doc in docs:
            offer_data = {
                "offer_id": str(doc.get("_id", "")),
                "platform": doc.get("platform", ""),
                "title": doc.get("title", ""),
                "offer": doc.get("offer", ""),
                "coupon_code": doc.get("coupon_code", ""),
                "url": doc.get("url", ""),
                "expiry_date": doc.get("expiry_date", ""),
                "flight_type": doc.get("flight_type", ""),
                "discount_type": "flat",
                "offer_type": "go"
            }
            offers.append(offer_data)
        
        print(f"✅ [GENERAL_OFFERS_ENHANCED] Retrieved {len(offers)} offers")
        return {"offers": offers, "count": len(offers)}
    
    except Exception as e:
        print(f"❌ [GENERAL_OFFERS_ENHANCED] Error: {e}")
        return {"offers": [], "count": 0, "error": str(e)}


def get_available_banks(platform: Optional[str] = None) -> List[str]:
    """
    Get list of unique banks that have payment offers.
    
    Args:
        platform: Optional platform filter
    
    Returns:
        List of bank names
    """
    try:
        mongo_client = mongoDB.get_mongo_client()
        collection = mongoDB.get_collection(mongo_client, "payment_offers")
        
        if collection is None:
            return []
        
        # Build query
        query = {"offer_type": "po"}
        if platform:
            query["platform"] = {"$regex": platform, "$options": "i"}
        
        banks = collection.distinct("bank", query)
        banks = [b for b in banks if b and b.strip()]  # Remove empty/None
        banks.sort()
        
        print(f"✅ [BANKS] Found {len(banks)} banks: {banks}")
        return banks
    
    except Exception as e:
        print(f"❌ [BANKS] Error: {e}")
        return []


# ============================================================================
# BACKWARD COMPATIBILITY - Keep your existing functions
# ============================================================================

def get_gift_coupons(query: str, k: int = 10, threshold: float = 0.75) -> Dict:
    """Original function - calls enhanced version with defaults."""
    return get_gift_coupons_enhanced(query, platform=None, k=k, threshold=threshold)


def get_payment_offers(query: str, bank: str, card_type: str, k: int = 10, threshold: float = 0.75) -> Dict:
    """Original function - calls enhanced version with defaults."""
    return get_payment_offers_enhanced(query, bank, card_type, platform=None, k=k, threshold=threshold)


def get_general_offers(query: str, k: int = 10) -> Dict:
    """Original function - calls enhanced version with defaults."""
    return get_general_offers_enhanced(query, platform=None, k=k)