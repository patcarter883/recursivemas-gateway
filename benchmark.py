"""Benchmark script for RecursiveMAS Gateway on port 8001.

Measures:
  - Cold-start / warm-endpoint latency
  - Response format compliance (OpenAI-compatible)
  - Throughput estimate (single-client serial)
  - Concurrent load (5 parallel requests)

Usage:
  uv run python benchmark.py
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from statistics import mean, stdev
from typing import List

import httpx

BASE_URL = "http://localhost:8001"
HEALTH_URL = f"{BASE_URL}/health"
CHAT_URL = f"{BASE_URL}/v1/chat/completions"

# Test prompts of varying complexity
PROMPTS = [
    "What is 2 + 2?",
    "Explain the Pythagorean theorem and give a numerical example.",
    "A train leaves Chicago at 60 mph heading east. Another leaves at 80 mph heading west. How far apart are they after 2 hours? Show your work.",
    "Derive the quadratic formula from ax^2 + bx + c = 0. List each algebraic step clearly.",
]

HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
}


@dataclass
class BenchmarkResult:
    prompt: str
    latency_ms: float
    status: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    output_preview: str
    response_valid: bool


async def health_check(client: httpx.AsyncClient) -> dict:
    r = await client.get(HEALTH_URL)
    r.raise_for_status()
    return r.json()


async def chat_once(
    client: httpx.AsyncClient,
    prompt: str,
    timeout: float = 600.0,
) -> BenchmarkResult:
    payload = {
        "model": "recursivemas",
        "messages": [
            {"role": "system", "content": "You are a helpful math assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 512,
    }
    t0 = time.perf_counter()
    r = await client.post(
        CHAT_URL,
        headers=HEADERS,
        json=payload,
        timeout=timeout,
    )
    latency_ms = (time.perf_counter() - t0) * 1000

    valid = False
    ptok = ctok = ttok = 0
    preview = ""
    if r.status_code == 200:
        try:
            body = r.json()
            # OpenAI shape checks
            assert "choices" in body and len(body["choices"]) > 0
            assert "message" in body["choices"][0]
            assert "content" in body["choices"][0]["message"]
            assert "usage" in body
            usage = body["usage"]
            ptok = usage.get("prompt_tokens", 0)
            ctok = usage.get("completion_tokens", 0)
            ttok = usage.get("total_tokens", 0)
            preview = body["choices"][0]["message"]["content"][:240]
            valid = True
        except Exception:
            valid = False
            preview = r.text[:240]

    return BenchmarkResult(
        prompt=prompt,
        latency_ms=latency_ms,
        status=r.status_code,
        prompt_tokens=ptok,
        completion_tokens=ctok,
        total_tokens=ttok,
        output_preview=preview,
        response_valid=valid,
    )


async def serial_benchmark(client: httpx.AsyncClient) -> List[BenchmarkResult]:
    print("\n--- Serial benchmark (1 request at a time) ---")
    results: List[BenchmarkResult] = []
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"  [{i}/{len(PROMPTS)}] Prompt: {prompt[:60]}...")
        res = await chat_once(client, prompt)
        results.append(res)
        print(
            f"       Status: {res.status} | Latency: {res.latency_ms:,.0f} ms | "
            f"Tokens: {res.total_tokens} | Valid: {res.response_valid}"
        )
        if res.output_preview:
            print(f"       Preview: {res.output_preview[:120]}...")
    return results


async def concurrent_benchmark(
    client: httpx.AsyncClient, concurrency: int = 5
) -> List[BenchmarkResult]:
    print(f"\n--- Concurrent benchmark ({concurrency} parallel requests) ---")
    # Use the medium prompt for all concurrent requests
    prompt = PROMPTS[1]

    async def run_one(idx: int) -> BenchmarkResult:
        print(f"  [spawn {idx+1}] starting...")
        res = await chat_once(client, prompt)
        print(
            f"  [done  {idx+1}] Status: {res.status} | Latency: {res.latency_ms:,.0f} ms"
        )
        return res

    results = await asyncio.gather(*(run_one(i) for i in range(concurrency)))
    return results


def print_summary(results: List[BenchmarkResult], title: str) -> None:
    latencies = [r.latency_ms for r in results if r.status == 200]
    tokens = [r.total_tokens for r in results if r.status == 200]
    valid_count = sum(1 for r in results if r.response_valid)
    error_count = sum(1 for r in results if r.status != 200)

    print(f"\n=== {title} ===")
    print(f"  Successful : {len(latencies)} / {len(results)}")
    print(f"  Valid JSON : {valid_count} / {len(results)}")
    print(f"  Errors     : {error_count}")
    if latencies:
        print(f"  Latency min/max/mean: {min(latencies):,.0f} / {max(latencies):,.0f} / {mean(latencies):,.0f} ms")
        if len(latencies) > 1:
            print(f"  Latency stdev        : {stdev(latencies):,.0f} ms")
    if tokens and latencies:
        total_time_s = sum(latencies) / 1000.0
        total_tok = sum(tokens)
        print(f"  Total tokens         : {total_tok}")
        print(f"  Effective throughput : {total_tok / total_time_s:.1f} tok/s (serial wall-clock)")
        # Per-request throughput (tokens / latency) average
        per_req_tput = [t / (l / 1000.0) for t, l in zip(tokens, latencies)]
        print(f"  Avg per-request tput : {mean(per_req_tput):.1f} tok/s")


async def main() -> None:
    print("RecursiveMAS Gateway Benchmark")
    print(f"Target: {CHAT_URL}")

    # Use a shared client with generous limits (latent rounds are silent)
    limits = httpx.Limits(max_connections=20, max_keepalive_connections=10)
    async with httpx.AsyncClient(limits=limits, timeout=httpx.Timeout(600.0)) as client:
        # Health
        health = await health_check(client)
        print(f"\nHealth check: {json.dumps(health)}")
        if not health.get("model_loaded"):
            print("WARNING: model_loaded is false — requests will fail with 503.")

        # Serial
        serial_results = await serial_benchmark(client)
        print_summary(serial_results, "Serial Results")

        # Concurrent
        concurrent_results = await concurrent_benchmark(client, concurrency=5)
        print_summary(concurrent_results, "Concurrent Results")

    print("\nBenchmark complete.")


if __name__ == "__main__":
    asyncio.run(main())
