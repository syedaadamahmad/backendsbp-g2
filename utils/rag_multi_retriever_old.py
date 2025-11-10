# rag_multi_retriever.py
import os
from datetime import datetime
from typing import List, Dict, Optional
from dotenv import load_dotenv
from utils import mongoDB
from langchain_aws import BedrockEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch

load_dotenv()

# Initialize embeddings once
embeddings = BedrockEmbeddings(
    model_id=os.getenv("EMBEDDING_MODEL_ID"),
    region_name=os.getenv("AWS_DEFAULT_REGION"),
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)

def get_gift_coupons(query: str, k: int = 10, threshold: float = 0.75) -> Dict:
    """
    Retrieve gift coupons using vector similarity search.
    """
    try:
        mongo_client = mongoDB.get_mongo_client()
        collection = mongoDB.get_collection(mongo_client, "gift_coupons")
        
        if collection is None:
            return {"offers": [], "count": 0, "collection": "gift_coupons", "error": "Collection not found"}
        
        vector_store = MongoDBAtlasVectorSearch(
            embedding=embeddings,
            collection=collection,
            index_name="vector_index",
        )
        
        retriever = vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": k, "score_threshold": threshold}
        )
        
        docs = retriever.invoke(query)
        
        offers = []
        for doc in docs:
            offer_data = {
                "platform": doc.metadata.get("platform", ""),
                "title": doc.metadata.get("title", ""),
                "offer": doc.metadata.get("offer", ""),
                "coupon_code": doc.metadata.get("coupon_code", ""),
                "url": doc.metadata.get("url", ""),
                "expiry_date": doc.metadata.get("expiry_date", ""),
                "flight_type": doc.metadata.get("flight_type", ""),
                "discount_type": "flat",  # Inferred from content
                "collection": "gift_coupons"
            }
            offers.append(offer_data)
        
        print(f"✅ [GIFT_COUPONS] Retrieved {len(offers)} offers")
        return {"offers": offers, "count": len(offers), "collection": "gift_coupons"}
    
    except Exception as e:
        print(f"❌ [GIFT_COUPONS] Error: {e}")
        return {"offers": [], "count": 0, "collection": "gift_coupons", "error": str(e)}


def get_payment_offers(query: str, bank: str, card_type: str, k: int = 10, threshold: float = 0.75) -> Dict:
    """
    Retrieve payment offers filtered by bank and card type using vector search.
    """
    try:
        mongo_client = mongoDB.get_mongo_client()
        collection = mongoDB.get_collection(mongo_client, "payment_offers")
        
        if collection is None:
            return {"offers": [], "count": 0, "collection": "payment_offers", "error": "Collection not found"}
        
        # Check if vector index exists
        vector_store = MongoDBAtlasVectorSearch(
            embedding=embeddings,
            collection=collection,
            index_name="vector_index",
        )
        
        retriever = vector_store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": k, "score_threshold": threshold}
        )
        
        docs = retriever.invoke(query)
        
        # Filter by bank and card_type in metadata
        offers = []
        for doc in docs:
            doc_bank = doc.metadata.get("bank", "").strip().lower()
            doc_card = doc.metadata.get("payment_mode", "").strip().lower()
            
            if bank.lower() in doc_bank and card_type.lower() in doc_card:
                offer_data = {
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
                    "discount_type": "percentage",  # Inferred
                    "collection": "payment_offers"
                }
                offers.append(offer_data)
        
        print(f"✅ [PAYMENT_OFFERS] Retrieved {len(offers)} offers for {bank} {card_type}")
        return {"offers": offers, "count": len(offers), "collection": "payment_offers"}
    
    except Exception as e:
        print(f"❌ [PAYMENT_OFFERS] Error: {e}")
        return {"offers": [], "count": 0, "collection": "payment_offers", "error": str(e)}


def get_general_offers(query: str, k: int = 10) -> Dict:
    """
    Retrieve general offers using keyword-based MongoDB text search (no vector index).
    Filters out expired offers.
    """
    try:
        mongo_client = mongoDB.get_mongo_client()
        collection = mongoDB.get_collection(mongo_client, "general_offers")
        
        if collection is None:
            return {"offers": [], "count": 0, "collection": "general_offers", "error": "Collection not found"}
        
        # Use MongoDB text search as fallback
        # Assumes a text index exists on 'offer' and 'title' fields
        today = datetime.utcnow().strftime("%Y-%m-%d")
        
        pipeline = [
            {"$match": {
                "$and": [
                    {"$or": [
                        {"offer": {"$regex": query, "$options": "i"}},
                        {"title": {"$regex": query, "$options": "i"}},
                        {"platform": {"$regex": query, "$options": "i"}}
                    ]},
                    {"$or": [
                        {"expiry_date": {"$gte": today}},
                        {"expiry_date": {"$exists": False}},
                        {"expiry_date": ""}
                    ]}
                ]
            }},
            {"$limit": k}
        ]
        
        docs = list(collection.aggregate(pipeline))
        
        offers = []
        for doc in docs:
            offer_data = {
                "platform": doc.get("platform", ""),
                "title": doc.get("title", ""),
                "offer": doc.get("offer", ""),
                "coupon_code": doc.get("coupon_code", ""),
                "url": doc.get("url", ""),
                "expiry_date": doc.get("expiry_date", ""),
                "flight_type": doc.get("flight_type", ""),
                "discount_type": "flat",
                "collection": "general_offers"
            }
            offers.append(offer_data)
        
        print(f"✅ [GENERAL_OFFERS] Retrieved {len(offers)} offers (keyword search)")
        return {"offers": offers, "count": len(offers), "collection": "general_offers"}
    
    except Exception as e:
        print(f"❌ [GENERAL_OFFERS] Error: {e}")
        # Fallback: return all non-expired offers
        try:
            today = datetime.utcnow().strftime("%Y-%m-%d")
            docs = list(collection.find({
                "$or": [
                    {"expiry_date": {"$gte": today}},
                    {"expiry_date": {"$exists": False}}
                ]
            }).limit(k))
            
            offers = []
            for doc in docs:
                offer_data = {
                    "platform": doc.get("platform", ""),
                    "title": doc.get("title", ""),
                    "offer": doc.get("offer", ""),
                    "coupon_code": doc.get("coupon_code", ""),
                    "url": doc.get("url", ""),
                    "expiry_date": doc.get("expiry_date", ""),
                    "flight_type": doc.get("flight_type", ""),
                    "discount_type": "flat",
                    "collection": "general_offers"
                }
                offers.append(offer_data)
            
            print(f"⚠️ [GENERAL_OFFERS] Using fallback retrieval: {len(offers)} offers")
            return {"offers": offers, "count": len(offers), "collection": "general_offers"}
        except:
            return {"offers": [], "count": 0, "collection": "general_offers", "error": str(e)}