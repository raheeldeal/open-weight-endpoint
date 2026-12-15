# open-weight-endpoint

Self-hosting gpt-oss-120b on one H100 costs **$0.40 per 1M output tokens** at full load, 2.3x what DeepInfra charges ($0.17). You can't win on price with one rented GPU.

This repo serves an open-weight model as an OpenAI-compatible API on one GPU, load-tests it, and turns the numbers into a price you can compare with hosted providers selling the same model.

## Result: you vs hosted gpt-oss-120b, by how busy your GPU is

Your cost per 1M output tokens, and how many times more that is than each provider's price. Below 1.0x you beat them.

| GPU busy | your $/1M out | DeepInfra $0.17 | CoreWeave $0.17 | Crusoe $0.25 | Baseten $0.50 | Groq $0.60 |
|---|---|---|---|---|---|---|
| 100% | $0.40 | 2.3x | 2.3x | 1.6x | 0.8x | 0.7x |
| 50% | $0.79 | 4.7x | 4.7x | 3.2x | 1.6x | 1.3x |
| 20% | $1.99 | 11.7x | 11.7x | 7.9x | 4.0x | 3.3x |
| 5% | $7.94 | 46.7x | 46.7x | 31.8x | 15.9x | 13.2x |

To match DeepInfra you would need the GPU 234% busy. Full latency and throughput numbers: [results/2026-12-15-h100-run1.md](results/2026-12-15-h100-run1.md).

## What I learned

- **Memory is the constraint, not speed.** The weights take 65.5 GB of the H100's 80 GB. What's left holds about 61,000 tokens of active conversations (the KV cache). With 2,000-token prompts that is about 27 users at once. Past that, requests wait: total throughput with long prompts fell from 1,286 tok/s at 32 users to 1,064 tok/s at 64.
- **One user gets about 180 tokens per second.** Speed is not the problem. Keeping the GPU full is.
- **Short prompts were still scaling at 128 users** (3,001 tok/s), so the true ceiling for short chats is higher than this sweep measured.
- **You only beat Baseten and Groq above roughly 80 to 100% utilization**, which few real services sustain.
- **The first boot crashed with CUDA out of memory** while vLLM repacked the MXFP4 weights. About 7 GB was free but fragmented. Setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` fixed it (see `serve.py`).

## Method

- **Hardware:** 1x H100 80 GB on Modal at $4.29/hr (per-second billing, list price, Dec 2026).
- **Server:** vLLM 0.18.1, `--max-model-len 16384`, `--gpu-memory-utilization 0.92`, MXFP4 weights as shipped.
- **Load:** 1, 8, 32, 64 and 128 concurrent users, with about 200-token and 2,000-token prompts. Every request generates exactly 256 output tokens. Prompts are random words so no prefix caching kicks in. The client runs on a Modal CPU box, not a laptop, so home network speed doesn't skew results.
- **Cost math:** $/1M output tokens = GPU $/hr divided by output tokens per hour. The whole GPU-hour is charged to output tokens, so input processing is free in this number. Hosted providers price input and output separately; compare on output.
- **Hosted prices:** DeepInfra, CoreWeave, Crusoe from artificialanalysis.ai (2026-12-14). Baseten from baseten.co/pricing and Groq from console.groq.com (2026-11-27). Re-check before quoting.

## Reproduce

About 15 GPU-minutes, around $1 to $2. The first boot downloads about 61 GB of weights.

```bash
pip install modal
modal setup
```

```bash
modal secret create inference-api-key VLLM_API_KEY=$(openssl rand -hex 24)
```

```bash
modal deploy serve.py
```

Wait until `curl <URL>/health` returns 200, then:

```bash
modal run loadtest.py --url <URL>
```

```bash
modal app stop gpt-oss-endpoint
```

The load test writes `report.md` and a JSON file in `results/`. The server also shuts itself off after 5 idle minutes. Call it like any OpenAI model:

```bash
curl <URL>/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{"model":"gpt-oss-120b","messages":[{"role":"user","content":"hi"}]}'
```

## Next experiments

1. `--kv-cache-dtype fp8`: roughly doubles conversation memory, which targets the main constraint.
2. Prefix caching with a shared system prompt: vLLM has it on by default, but this test's random prompts never reuse it. Real apps with a long shared system prompt could get input nearly free.
3. Speculative decoding (EAGLE3): faster per user. Check that total throughput rises too.
4. H200 (141 GB): more memory per dollar or less? Which matters more, $/hr or tok/s?
5. Private, no-egress deployment: price the case where data can't leave your network, where hosted providers aren't an option.

## License

MIT
