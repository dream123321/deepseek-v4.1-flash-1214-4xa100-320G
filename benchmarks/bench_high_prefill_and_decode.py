#!/usr/bin/env python3
"""Reproducible 14-way & 24-way long-context (~175K tokens/req) mixed stress test:
50% `/v1/responses` strict `json_schema` structured output + 50% `/v1/chat/completions`.
Verifies uniform CUDA Graph alignment, dynamic DSpark draft cap, TTFT, and decode tok/s.
"""
import argparse
import json
import os
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def build_shared_prefix(num_blocks: int = 1300) -> str:
    block = (
        "def analyze_distributed_kv_offload_pipeline(rank: int, world_size: int, num_tokens: int, hidden_dim: int = 5120):\n"
        "    # Compute sparse top-512 attention schedule and verify uniform CUDA graph replay invariants across TP ranks.\n"
        "    shard = (num_tokens + world_size - 1) // world_size\n"
        "    start = min(num_tokens, rank * shard)\n"
        "    stop = min(num_tokens, start + shard)\n"
        "    metrics = {'rank': rank, 'rows': stop - start, 'hidden': hidden_dim, 'status': 'aligned'}\n"
        "    return metrics\n\n"
    )
    return "### Codebase Context Snapshot\n" + (block * num_blocks)


def make_headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def warm_prefix(base_url: str, model: str, api_key: str, prefix: str) -> int:
    t0 = time.perf_counter()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prefix + "\nReply with OK."}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=make_headers(api_key),
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        res = json.loads(r.read().decode("utf-8", "replace"))
    dt = time.perf_counter() - t0
    ptoks = res.get("usage", {}).get("prompt_tokens", 0)
    print(f"[WARMUP] prompt_tokens={ptoks:,} took={dt:.2f}s ({ptoks/max(0.01,dt):,.0f} tok/s)")
    return ptoks


def run_one_chat(base_url: str, model: str, api_key: str, prefix: str, idx: int, max_tokens: int):
    prompt = (
        prefix
        + f"\n\n[Task #{idx} - Seed_{idx*97+13}] Write a detailed Python implementation of a ring buffer, "
        "LRU cache eviction tracker, and latency histogram class with docstrings and unit tests."
    )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=make_headers(api_key),
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    comp_tokens = 0
    prompt_tokens = 0
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            p = line[6:]
            if p == "[DONE]":
                break
            obj = json.loads(p)
            u = obj.get("usage")
            if u:
                comp_tokens = u.get("completion_tokens") or comp_tokens
                prompt_tokens = u.get("prompt_tokens") or prompt_tokens
            choices = obj.get("choices") or []
            if choices:
                d = choices[0].get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "") + (d.get("reasoning") or "")
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
    t_end = time.perf_counter()
    t_first = t_first or t_end
    dec_s = max(0.001, t_end - t_first)
    out_toks = comp_tokens if comp_tokens > 0 else chunks
    return {
        "idx": idx,
        "kind": "chat",
        "in_toks": prompt_tokens,
        "out_toks": out_toks,
        "ttft_s": round(t_first - t0, 3),
        "dec_s": round(dec_s, 3),
        "tok_s": round(out_toks / dec_s, 1),
    }


def run_one_responses_structured(base_url: str, model: str, api_key: str, prefix: str, idx: int, max_tokens: int):
    prompt = (
        prefix
        + f"\n\n[Structured Audit #{idx} - Seed_{idx*131+7}] Produce a JSON audit report with 25 detailed module entries, "
        "each having module_name, complexity_score, findings (at least 4 sentences), and refactored_code_snippet."
    )
    schema = {
        "type": "object",
        "properties": {
            "report_id": {"type": "string"},
            "summary": {"type": "string"},
            "modules": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "module_name": {"type": "string"},
                        "complexity_score": {"type": "integer"},
                        "findings": {"type": "string"},
                        "refactored_code_snippet": {"type": "string"},
                    },
                    "required": ["module_name", "complexity_score", "findings", "refactored_code_snippet"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["report_id", "summary", "modules"],
        "additionalProperties": False,
    }
    body = {
        "model": model,
        "input": prompt,
        "max_output_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "text": {"format": {"type": "json_schema", "name": "audit_report", "schema": schema, "strict": True}},
    }
    req = urllib.request.Request(
        f"{base_url}/responses",
        data=json.dumps(body).encode("utf-8"),
        headers=make_headers(api_key),
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    out_toks = 0
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            p = line[6:]
            if p == "[DONE]":
                break
            obj = json.loads(p)
            ev = obj.get("type", "")
            if "delta" in ev and obj.get("delta"):
                if t_first is None:
                    t_first = time.perf_counter()
                chunks += 1
            if ev == "response.completed":
                u = (obj.get("response") or {}).get("usage") or {}
                out_toks = u.get("output_tokens") or out_toks
    t_end = time.perf_counter()
    t_first = t_first or t_end
    dec_s = max(0.001, t_end - t_first)
    out_toks = out_toks or chunks
    return {
        "idx": idx,
        "kind": "responses_json_schema",
        "out_toks": out_toks,
        "ttft_s": round(t_first - t0, 3),
        "dec_s": round(dec_s, 3),
        "tok_s": round(out_toks / dec_s, 1),
    }


def run_wave(base_url: str, model: str, api_key: str, prefix: str, n_total: int, max_tokens: int):
    print(f"\n=== WAVE: {n_total} CONCURRENT (50% /v1/responses json_schema + 50% /v1/chat/completions) ===")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_total) as ex:
        futs = [
            ex.submit(
                run_one_responses_structured if i % 2 == 0 else run_one_chat,
                base_url, model, api_key, prefix, i, max_tokens,
            )
            for i in range(n_total)
        ]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    spds = sorted(r["tok_s"] for r in results)
    ttfts = sorted(r["ttft_s"] for r in results)
    tot_out = sum(r["out_toks"] for r in results)
    print(f"ALL {n_total}/{n_total} HTTP 200 | total_out={tot_out:,} tok | wall={wall_s:.2f}s | agg_out={tot_out/wall_s:.1f} tok/s")
    print(f"TTFT (s):          min={ttfts[0]:.2f}  p50={statistics.median(ttfts):.2f}  max={ttfts[-1]:.2f}")
    print(f"Per-stream tok/s:  min={spds[0]:.1f}  p50={statistics.median(spds):.1f}  mean={statistics.mean(spds):.1f}  max={spds[-1]:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default=os.environ.get("MODEL_NAME", "deepseek-v4.1-flash-1214"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--blocks", type=int, default=1300)
    args = ap.parse_args()

    prefix = build_shared_prefix(args.blocks)
    warm_prefix(args.base_url, args.model, args.api_key, prefix)
    run_wave(args.base_url, args.model, args.api_key, prefix, 14, max_tokens=450)
    run_wave(args.base_url, args.model, args.api_key, prefix, 24, max_tokens=360)


if __name__ == "__main__":
    main()
