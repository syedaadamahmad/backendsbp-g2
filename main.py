# main.py
import os
import csv
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from utils import model_with_tool, mongoDB
from utils.get_flights import get_flight_with_aggregator
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import traceback

app = FastAPI()

# ✅ CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Ensure MongoDB connection pooling on startup
@app.on_event("startup")
async def startup_event():
    """Initialize MongoDB connection pool on startup."""
    mongoDB.get_mongo_client()
    print("✅ MongoDB connection pool initialized")

@app.on_event("shutdown")
async def shutdown_event():
    """Close MongoDB connections on shutdown."""
    mongoDB.close_mongo_connection()
    print("✅ MongoDB connection pool closed")

# -------------------------------
# Request body models
# -------------------------------
class ChatMessage(BaseModel):
    role: str  # "human" or "ai"
    content: str

class ChatContext(BaseModel):
    """Optional context for nested chat flows."""
    nested_chat: Optional[bool] = False
    booking_platform: Optional[str] = None
    base_price: Optional[float] = None
    flight_type: Optional[str] = "domestic"

class ChatRequest(BaseModel):
    chat_history: List[Dict[str, Any]]  # Changed from List[dict] for better typing
    context: Optional[ChatContext] = None  # NEW: Context for nested offers

# -------------------------------
# Routes
# -------------------------------

@app.get("/")
def home():
    return {
        "message": "SmartBhai Backend API",
        "version": "2.0",
        "endpoints": [
            "/chat - Main chat endpoint",
            "/get_latest_deals - Fetch all deals",
            "/flights/search - Direct flight search",
            "/health - Health check"
        ]
    }

@app.get("/health")
def health_check():
    """Health check endpoint for monitoring."""
    try:
        # Test MongoDB connection
        client = mongoDB.get_mongo_client()
        if client is not None:
            client.admin.command('ping')
            db_status = "connected"
        else:
            db_status = "disconnected"
        
        return {
            "status": "healthy",
            "database": db_status
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e)
        }

@app.post("/chat")
async def chat(req: ChatRequest):
    """
    Unified chat endpoint handling:
    1️⃣ Main flight search chat (SerpAPI queries)
    2️⃣ Nested offer chat (offer orchestration)
    
    The context field determines which flow to use:
    - context.nested_chat=True → Offer orchestration mode
    - context.nested_chat=False/None → Flight search mode
    """
    try:
        # Extract context if provided
        context = req.context or ChatContext()
        
        # Pass context to rag_agent
        result = model_with_tool.rag_agent(
            chat_history=req.chat_history,
            nested_chat=context.nested_chat,
            platform=context.booking_platform,
            base_price=context.base_price,
            flight_type=context.flight_type,
        )

        return result

    except Exception as e:
        print(f"❌ [chat] Error: {e}")
        traceback.print_exc()
        return {
            "content": "⚠️ Something went wrong. Please try again.",
            "error": str(e),
            "flight_data": None
        }

@app.get("/get_latest_deals")
def get_latest_deals():
    """
    Fetch all deals from MongoDB (or CSV fallback).
    Returns combined data from all three collections.
    """
    EXPECTED_COLUMNS = [
        "platform", "title", "offer", "coupon_code", "bank",
        "payment_mode", "url", "expiry_date", "terms_and_conditions", "flight_type"
    ]
    
    # CSV fallback (if needed)
    CSV_FILE_PATH = os.getenv("CSV_FILE_PATH", "./data/deals.csv")
    
    try:
        if os.path.exists(CSV_FILE_PATH):
            print("📁 [get_latest_deals] Using CSV fallback")
            deals = []
            with open(CSV_FILE_PATH, newline="", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                for row in reader:
                    normalized = {k: (row.get(k, "") or "") for k in EXPECTED_COLUMNS}
                    deals.append(normalized)
            return JSONResponse(content={"deals": deals, "source": "csv"})
    except Exception as e:
        print(f"⚠️ [get_latest_deals] CSV read error: {e}")

    # MongoDB retrieval
    try:
        print("💾 [get_latest_deals] Fetching from MongoDB")
        client = mongoDB.get_mongo_client()
        
        all_deals = []
        
        # Fetch from all three collections
        for collection_name in ["gift_coupons", "payment_offers", "general_offers"]:
            coll = mongoDB.get_collection(client, collection_name)
            if coll:
                docs = list(coll.find({}, {"_id": 0, "embedding": 0}))
                # Add collection tag
                for doc in docs:
                    doc["collection"] = collection_name
                all_deals.extend(docs)
        
        if not all_deals:
            raise ValueError("No deals found in any collection")
        
        # Normalize fields
        normalized_docs = []
        for d in all_deals:
            normalized = {k: d.get(k, "") for k in EXPECTED_COLUMNS}
            normalized["collection"] = d.get("collection", "unknown")
            normalized_docs.append(normalized)
        
        print(f"✅ [get_latest_deals] Retrieved {len(normalized_docs)} total deals")
        return JSONResponse(content={
            "deals": normalized_docs,
            "source": "mongodb",
            "count": len(normalized_docs)
        })
        
    except Exception as e:
        print(f"❌ [get_latest_deals] MongoDB error: {e}")
        traceback.print_exc()
        return JSONResponse(
            content={"deals": [], "error": str(e), "source": "error"},
            status_code=500
        )

@app.post("/flights/search")
async def flight_search(req: Request):
    """
    Direct flight search endpoint (bypasses chat interface).
    
    Example JSON body:
    {
        "departure_id": "DEL",
        "arrival_id": "BOM",
        "departure_date": "2025-11-28",
        "include_airlines": "AI,6E",
        "max_price": "10000"
    }
    """
    try:
        data = await req.json()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {str(e)}")

    # Validate required fields
    required_fields = ["departure_id", "arrival_id", "departure_date"]
    for field in required_fields:
        if not data.get(field):
            raise HTTPException(status_code=400, detail=f"Missing required field: {field}")

    try:
        print(f"✈️ [flight_search] Searching flights: {data.get('departure_id')} → {data.get('arrival_id')}")
        
        result = get_flight_with_aggregator.invoke({
            "departure_id": data["departure_id"],
            "arrival_id": data["arrival_id"],
            "departure_date": data["departure_date"],
            "include_airlines": data.get("include_airlines"),
            "max_price": data.get("max_price"),
        })
        
        return JSONResponse(content={
            "results": result,
            "count": len(result) if result else 0
        })
        
    except Exception as e:
        print(f"❌ [flight_search] Error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/offers/search")
async def offer_search(req: Request):
    """
    Direct offer search endpoint (bypasses chat).
    
    Example JSON body:
    {
        "offer_type": "payment",
        "bank": "HDFC",
        "card_type": "Credit Card",
        "query": "flight cashback"
    }
    """
    try:
        data = await req.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    
    offer_type = data.get("offer_type", "general")
    
    try:
        from utils.offer_orchestrator_tool import offer_orchestrator_tool
        
        result = offer_orchestrator_tool.invoke({
            "query": data.get("query", "flight offers"),
            "offer_type": offer_type,
            "bank": data.get("bank"),
            "card_type": data.get("card_type"),
            "base_price": data.get("base_price"),
            "build_combo": data.get("build_combo", False)
        })
        
        return JSONResponse(content={"result": result})
        
    except Exception as e:
        print(f"❌ [offer_search] Error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# Optional: Prometheus metrics endpoint
try:
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    from fastapi.responses import Response
    
    @app.get("/metrics")
    def metrics():
        """Expose Prometheus metrics."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
except ImportError:
    print("⚠️ prometheus_client not installed, /metrics endpoint disabled")