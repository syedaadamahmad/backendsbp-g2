from serpapi import GoogleSearch
params = {
    "api_key": "e838aa38aa912c3037ce67bc8a1bc9315f3b751a13fe99f37583ab17eaf178c4",
    "engine": "google_flights",
    "hl": "en",
    "gl": "in",
    "currency": "INR",
    "departure_id": "DEL",
    "arrival_id": "BOM",
    "outbound_date": "2025-11-28",
    "show_hidden": "true",
    # "deep_search": "true",
    "include_airlines": "AI",
    "max_price": 8000,
    "type": 2,
    "no_cache": "true"
}
print(params)
res = GoogleSearch(params).get_dict()
print("keys:", res.keys())
print("best_flights", len(res.get("best_flights", [])))
print("other_flights", len(res.get("other_flights", [])))
print(res.get("error"))
