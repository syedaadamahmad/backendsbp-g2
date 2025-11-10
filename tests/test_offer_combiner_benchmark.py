"""
Benchmark Test — Offer Combiner Engine
--------------------------------------
Validates concurrency, latency, and Prometheus metrics correctness.
"""
import asyncio
import time
import statistics
import pytest
from utils.rag_offer_tool import offer_combiner_tool
from utils.prometheus_metrics import (
    OFFER_REQUESTS_TOTAL,
    OFFER_FAILURES_TOTAL,
    OFFER_LATENCY,
    OFFER_CONCURRENCY,
)


@pytest.mark.asyncio
async def test_offer_combiner_benchmark():
    N = 20
    BASE_PRICE = 10000.0
    PLATFORM = "yatra"
    FLIGHT_TYPE = "domestic"
    USER_BANK = "HDFC"
    CARD_TYPE = "Credit"

    print(f"\n🚀 Launching {N} concurrent offer-combiner tasks...")

    async def run_single(i):
        start = time.perf_counter()
        try:
            res = await asyncio.to_thread(
                offer_combiner_tool.invoke,
                {
                    "base_price": BASE_PRICE,
                    "user_bank": USER_BANK,
                    "card_type": CARD_TYPE,
                    "platform": PLATFORM,
                    "flight_type": FLIGHT_TYPE,
                    "query_text": f"{USER_BANK} {CARD_TYPE} flight offers on {PLATFORM}",
                },
            )
            latency = time.perf_counter() - start
            return {"ok": True, "latency": latency, "result": res}
        except Exception as e:
            latency = time.perf_counter() - start
            return {"ok": False, "latency": latency, "error": str(e)}

    results = await asyncio.gather(*(run_single(i) for i in range(N)))
    latencies = [r["latency"] for r in results]
    successes = [r for r in results if r["ok"]]
    failures = [r for r in results if not r["ok"]]

    assert len(successes) > 0, "No successful responses"
    assert OFFER_CONCURRENCY._value.get() == 0, "Concurrency gauge did not reset"
    assert OFFER_REQUESTS_TOTAL._value.get() >= N, "Requests counter not incremented"

    avg_latency = statistics.mean(latencies)
    p95_latency = sorted(latencies)[int(0.95 * len(latencies)) - 1]
    failure_rate = len(failures) / N * 100

    print(f"\n✅ Benchmark Summary")
    print(f"   Total requests: {N}")
    print(f"   Successes: {len(successes)} | Failures: {len(failures)} ({failure_rate:.1f}%)")
    print(f"   Avg latency: {avg_latency:.3f}s | P95 latency: {p95_latency:.3f}s")
    print(f"   OFFER_REQUESTS_TOTAL: {OFFER_REQUESTS_TOTAL._value.get()}")
    print(f"   OFFER_FAILURES_TOTAL: {OFFER_FAILURES_TOTAL._value.get()}")
    print(f"   OFFER_CONCURRENCY (post-run): {OFFER_CONCURRENCY._value.get()}")

    # ---- Prometheus Histogram summary ----
    total_seconds = None
    count = None
    mean_latency = None

    try:
        # Some versions of prometheus_client expose ._sum/_count directly
        # others wrap values inside MetricWrapper
        if hasattr(OFFER_LATENCY, "_sum") and hasattr(OFFER_LATENCY, "_count"):
            total_attr = OFFER_LATENCY._sum
            count_attr = OFFER_LATENCY._count

            # If they’re MutexValue wrappers, call .get()
            total_seconds = total_attr.get() if hasattr(total_attr, "get") else total_attr
            count = count_attr.get() if hasattr(count_attr, "get") else count_attr
            mean_latency = round(total_seconds / count, 3) if count else 0.0
        else:
            total_seconds = "n/a"
            count = "n/a"
            mean_latency = "n/a"
    except Exception as e:
        print(f"⚠️ Could not read Prometheus histogram values: {e}")
        total_seconds = "n/a"
        count = "n/a"
        mean_latency = "n/a"

    print(f"   OFFER_LATENCY total observed seconds: {total_seconds}")
    print(f"   OFFER_LATENCY count: {count}")
    print(f"   OFFER_LATENCY mean (Prometheus): {mean_latency}")
