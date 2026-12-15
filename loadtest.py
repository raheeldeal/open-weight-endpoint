"""
Load-test the endpoint and turn the numbers into $ per 1M tokens.

    modal run loadtest.py --url https://<you>--gpt-oss-endpoint-serve.modal.run

The test client runs on a cheap Modal CPU box (not your Mac), so home Wi-Fi and
laptop memory don't pollute the numbers. Results land in results/ and report.md.
"""
import asyncio
import json
import os
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

GPU_USD_HR = 4.29          # Modal H100, $0.001192/s, modal.com/pricing, checked 2026-12-15
CONCURRENCY = [1, 8, 32, 64, 128]
INPUT_LENS = [200, 2000]   # short chat vs RAG-style long prompt (approx tokens)
OUT_LEN = 256              # fixed output length so runs compare cleanly

# Hosted price for the SAME model, USD per 1M tokens (input, output). Dated; re-check before publishing.
HOSTED = {
    "DeepInfra": (0.037, 0.17),   # artificialanalysis.ai, 2026-12-14
    "CoreWeave": (0.03, 0.17),    # artificialanalysis.ai, 2026-12-14
    "Crusoe": (0.05, 0.25),       # artificialanalysis.ai, 2026-12-14
    "Baseten": (0.10, 0.50),      # baseten.co/pricing, 2026-11-27
    "Groq": (0.15, 0.60),         # console.groq.com, 2026-11-27
}

app = modal.App("gpt-oss-loadtest")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("httpx==0.28.1")

WORDS = ("ledger settlement margin collateral basis spread yield token vault custody "
         "liquidity order book clearing netting risk limit exposure hedge").split()


def make_prompt(n_tokens: int) -> str:
    # ~1 token per word for these common words; random so the server can't reuse cached prefixes
    return " ".join(random.choice(WORDS) for _ in range(n_tokens))


async def one_request(client, url, key, prompt):
    body = {
        "model": "gpt-oss-120b",
        "messages": [{"role": "user", "content": "Continue this text:\n" + prompt}],
        "max_tokens": OUT_LEN,
        "ignore_eos": True,  # vLLM extra: always generate exactly OUT_LEN tokens
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft, usage = None, None
    async with client.stream("POST", f"{url}/v1/chat/completions", json=body,
                             headers={"Authorization": f"Bearer {key}"}) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for c in chunk.get("choices", []):
                d = c.get("delta", {})
                if ttft is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    out_toks = usage["completion_tokens"] if usage else OUT_LEN
    in_toks = usage["prompt_tokens"] if usage else 0
    tpot = (total - ttft) / max(out_toks - 1, 1) if ttft else None
    return {"ttft": ttft, "tpot": tpot, "total": total, "in": in_toks, "out": out_toks}


async def run_level(url, key, in_len, conc):
    import httpx
    n = max(16, conc * 4)
    prompts = [make_prompt(in_len) for _ in range(n)]
    sem = asyncio.Semaphore(conc)
    async with httpx.AsyncClient(timeout=600) as client:
        async def guarded(p):
            async with sem:
                return await one_request(client, url, key, p)
        await one_request(client, url, key, make_prompt(in_len))  # warmup
        t0 = time.perf_counter()
        rs = await asyncio.gather(*[guarded(p) for p in prompts])
        wall = time.perf_counter() - t0
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
    ttfts = [r["ttft"] for r in rs if r["ttft"]]
    tpots = [r["tpot"] for r in rs if r["tpot"]]
    out_total = sum(r["out"] for r in rs)
    in_total = sum(r["in"] for r in rs)
    return {
        "input_len": in_len, "concurrency": conc, "requests": n, "wall_s": round(wall, 2),
        "ttft_p50_ms": round(statistics.median(ttfts) * 1000), "ttft_p99_ms": round(q(ttfts, 0.99) * 1000),
        "tpot_p50_ms": round(statistics.median(tpots) * 1000, 1),
        "per_user_tok_s": round(1 / statistics.median(tpots), 1),
        "agg_out_tok_s": round(out_total / wall, 1),
        "agg_in_tok_s": round(in_total / wall, 1),
        "avg_in_tokens": round(in_total / n),
    }


@app.function(image=image, secrets=[modal.Secret.from_name("inference-api-key")], timeout=3600)
def sweep(url: str) -> list:
    key = os.environ["VLLM_API_KEY"]
    out = []
    for in_len in INPUT_LENS:
        for c in CONCURRENCY:
            r = asyncio.run(run_level(url, key, in_len, c))
            print(r)
            out.append(r)
    return out


def cost_per_m(tok_s: float) -> float:
    return GPU_USD_HR / (tok_s * 3600) * 1e6 if tok_s else float("inf")


def report(rows: list) -> str:
    L = [f"# gpt-oss-120b on 1x H100 (Modal, ${GPU_USD_HR}/hr): measured {datetime.now(timezone.utc):%Y-%m-%d}", ""]
    L += ["## Throughput and latency", "",
          "| input | users | TTFT p50 | TTFT p99 | ms/token | tok/s per user | total out tok/s | $/1M out (GPU at 100%) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['avg_in_tokens']} | {r['concurrency']} | {r['ttft_p50_ms']} ms | {r['ttft_p99_ms']} ms | "
                 f"{r['tpot_p50_ms']} | {r['per_user_tok_s']} | {r['agg_out_tok_s']} | ${cost_per_m(r['agg_out_tok_s']):.3f} |")
    best = max(rows, key=lambda r: r["agg_out_tok_s"])
    full = cost_per_m(best["agg_out_tok_s"])
    L += ["", f"Best config: {best['concurrency']} users, {best['avg_in_tokens']}-token prompts: "
          f"**${full:.3f} per 1M output tokens** with the GPU busy 100% of the time.", "",
          "Method note: $/1M charges the whole GPU-hour to output tokens (input processing rides free). "
          "Hosted providers split it into an input and an output price; compare on output.", "",
          "## You vs hosted gpt-oss-120b, by how busy your GPU is", "",
          "| GPU busy | your $/1M out | " + " | ".join(HOSTED) + " |", "|---|---|" + "---|" * len(HOSTED)]
    for util in [1.0, 0.5, 0.2, 0.05]:
        mine = full / util
        cells = [f"${o:.2f} ({mine / o:.1f}x)" for _, o in HOSTED.values()]
        L.append(f"| {int(util * 100)}% | ${mine:.2f} | " + " | ".join(cells) + " |")
    L += ["", "(Nx) = how many times more it costs you per token than that provider charges. "
          "Below 1.0x you beat them.", "",
          f"Utilization you'd need to match DeepInfra's $0.17: {full / 0.17 * 100:.0f}% "
          "(above 100% means you can't, at any load, with this setup)."]
    return "\n".join(L)


@app.local_entrypoint()
def main(url: str):
    url = url.rstrip("/")
    rows = sweep.remote(url)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    here = Path(__file__).parent
    (here / "results").mkdir(exist_ok=True)
    (here / "results" / f"sweep-{stamp}.json").write_text(json.dumps(rows, indent=2))
    md = report(rows)
    (here / "report.md").write_text(md)
    print(md)
