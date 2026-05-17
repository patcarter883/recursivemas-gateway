"""Quick benchmark of RecursiveMAS Gateway on port 8001."""
import asyncio
import time
import statistics
from dataclasses import dataclass
import httpx

URL = "http://localhost:8001/v1/chat/completions"
PROMPT = "Explain the Pythagorean theorem in detail."
PAYLOAD = {
    "model": "recursivemas",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": PROMPT},
    ],
    "max_tokens": 256,
    "temperature": 0.6,
    "top_p": 0.95,
}


async def request_once(client, label):
    t0 = time.perf_counter()
    r = await client.post(URL, json=PAYLOAD, timeout=600.0)
    latency = (time.perf_counter() - t0) * 1000
    body = r.json()
    content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
    usage = body.get("usage", {})
    print(
        f"  [{label}] HTTP:{r.status_code}  Latency:{latency:>8.1f}ms  "
        f"Tokens:{usage.get('completion_tokens',0):>3}/{usage.get('total_tokens',0):>3}  "
        f"Content:{len(content):>4}chars  "
        f"Preview: {content[:60]}..."
    )
    return {"latency_ms": latency, "status": r.status_code, "content_len": len(content),
            "total_tokens": usage.get("total_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)}


async def main():
    print("=== RecursiveMAS Gateway Benchmark  ===")
    print(f"Target: {URL}")
    print(f"Prompt: {PROMPT[:50]}...")
    limits = httpx.Limits(max_connections=20)

    async with httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(600.0)) as client:
        # Health
        h = (await client.get("http://localhost:8001/health")).json()
        print(f"\nHealth: model_loaded={h.get('model_loaded')}")

        # Warm-up
        print("\n--- Warm-up request ---")
        w = await request_once(client, "W")
        if w["status"] != 200 or w["content_len"] == 0:
            print("WARN: warm-up produced bad output, continuing anyway...")

        # Serial: 4 sequential requests
        print("\n--- Serial: 4 sequential requests ---")
        serial = await asyncio.gather(*[request_once(client, f"S{i + 1}") for i in range(4)])

        # Concurrent: 5 parallel requests
        print("\n--- Concurrent: 5 parallel requests ---")
        concurrent = await asyncio.gather(*[request_once(client, f"C{i + 1}") for i in range(5)])

    def summarize(name, results):
        ok = [r for r in results if r["status"] == 200 and r["content_len"] > 0]
        if not ok:
            print(f"\n{name}: No successful responses!")
            return
        lats = [r["latency_ms"] for r in ok]
        toks = [r["total_tokens"] for r in ok]
        ctok = [r["completion_tokens"] for r in ok]
        total_time_s = sum(lats) / 1000.0
        print(f"\n=== {name} Summary ===")
        print(f"  Valid responses : {len(ok)}/{len(results)}")
        print(f"  Latency (min/avg/max): {min(lats):.0f} / {statistics.mean(lats):.0f} / {max(lats):.0f} ms")
        if len(lats) > 1:
            print(f"  Latency stdev        : {statistics.stdev(lats):.0f} ms")
        print(f"  Total tokens         : {sum(toks)}")
        print(f"  Completion tokens    : {sum(ctok)}")
        print(f"  Wall-clock throughput: {sum(toks)/total_time_s:.1f} total-tok/s")
        print(f"  Avg per-req tput     : {statistics.mean([c/(l/1000) for c,l in zip(ctok, lats)]):.1f} completion-tok/s")

    summarize("Serial Results", serial)
    summarize("Concurrent Results", concurrent)
    print("\nBenchmark complete.")


if __name__ == "__main__":
    asyncio.run(main())
