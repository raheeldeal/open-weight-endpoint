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

To match DeepInfra you would need the GPU 234% busy. Full numbers: [run 1](results/2026-12-15-h100-run1.md), [run 2 with fp8 KV cache](results/2026-12-15-h100-run2-fp8.md).

## What I learned

- **Memory limits long prompts, not short ones.** The weights take 65.5 GB of the H100's 80 GB. What's left holds about 61,000 tokens of active conversations (the KV cache), about 27 users with 2,000-token prompts. Past that, requests wait: in run 1, long-prompt throughput fell from 1,286 tok/s at 32 users to 1,064 tok/s at 64. Run 2 (below) doubled that memory and fixed most of it.
- **One user gets about 180 tokens per second.** Speed is not the problem. Keeping the GPU full is.
- **Short prompts were still scaling at 128 users** (3,001 tok/s), so the true ceiling for short chats is higher than this sweep measured.
- **You only beat Baseten and Groq above roughly 80 to 100% utilization**, which few real services sustain.
- **The first boot crashed with CUDA out of memory** while vLLM repacked the MXFP4 weights. About 7 GB was free but fragmented. Setting `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` fixed it (see `serve.py`).

## Run 2: fp8 KV cache

`--kv-cache-dtype fp8` stores each conversation's working memory in 8 bits instead of 16. Same GPU, same price, one flag.

| | run 1 | run 2 (fp8) | change |
|---|---|---|---|
| KV cache capacity | 61,488 tokens | 122,992 tokens | 2.0x |
| Long prompts, 64 users: total tok/s | 1,064 | 1,733 | +63% |
| Long prompts, 64 users: TTFT p99 | 15.8 s | 5.6 s | 2.8x faster |
| Long prompts: best $/1M out | $0.81 | $0.69 | -15% |
| Short prompts, 128 users: total tok/s | 3,001 | 2,881 | -4% (noise) |
| Short prompts: best $/1M out | $0.40 | $0.41 | no change |

- **fp8 helps exactly where memory was the limit:** long prompts at high load. It is now the default in `serve.py`.
- **It does nothing for short prompts**, which never ran out of memory. The headline $0.40 doesn't move, so memory alone can't close the gap to $0.17.
- **Long prompts now flatten at about 1,700 tok/s** from 64 to 128 users. The next limit is compute: processing 2,000-token prompts takes the GPU's time away from generating.

## Private mode: no outbound internet

`serve_private.py` runs the same model where the GPU can't call out. This is the setup for teams whose data must not leave their control.

- **Egress blocked:** the container only allows outbound traffic to `192.0.2.0/24`, a reserved address block that routes nowhere. Inbound requests still arrive through an encrypted tunnel.
- **Weights load offline** from the cached volume (`HF_HUB_OFFLINE=1`). gpt-oss's tokenizer normally downloads its vocabulary at startup, so the vocab files are baked into the image at build time. vLLM's usage stats are off.
- **Region pinned to the EU**, so the GPU and every prompt it sees stay there.
- **Proof, from the boot log of the run on 2026-12-15:**

```
EGRESS CHECK https://huggingface.co: BLOCKED (URLError: <urlopen error [Errno 101] Network is unreachable>)
EGRESS CHECK https://example.com: BLOCKED (URLError: <urlopen error [Errno 101] Network is unreachable>)
EGRESS CHECK 1.1.1.1:443 (raw IP, skips DNS): BLOCKED (ConnectionRefusedError: [Errno 111] Connection refused)
```

The same boot then answered three test requests through the tunnel. It was ready 208 seconds after launch.

**Why a Sandbox, not the normal endpoint:** Modal Functions have `block_network=True`, and it does block egress. But it removes the network interface entirely, so the web endpoint can't start (`OSError: No such device`). Modal Sandboxes take an outbound allowlist and still accept inbound traffic through a tunnel. The trade-off: the URL is a temporary tunnel per sandbox, not a stable endpoint, and the script manages the lifecycle itself.

**What this does not prove:**
- Modal still runs the hardware, the tunnel and the logs. This is not air-gapped or on-prem; your prompts still pass through Modal's infrastructure.
- Blocking egress stops the model server from sending data out. It does not encrypt data in use on the GPU.
- The allowlist is enforced by Modal, so you are trusting Modal's network controls.

For truly on-prem deployment, the same `vllm serve` command and offline settings work on your own GPU box.

## Method

- **Hardware:** 1x H100 80 GB on Modal at $4.29/hr (per-second billing, list price, Dec 2026).
- **Server:** vLLM 0.18.1, `--max-model-len 16384`, `--gpu-memory-utilization 0.92`, MXFP4 weights as shipped.
- **Load:** 1, 8, 32, 64 and 128 concurrent users, with about 200-token and 2,000-token prompts. Every request generates exactly 256 output tokens. Prompts are random words so no prefix caching kicks in. The client runs on a Modal CPU box, not a laptop, so home network speed doesn't skew results.
- **Cost math:** $/1M output tokens = GPU $/hr divided by output tokens per hour. The whole GPU-hour is charged to output tokens, so input processing is free in this number. Hosted providers price input and output separately; compare on output.
- **Hosted prices:** DeepInfra, CoreWeave, Crusoe from artificialanalysis.ai (2026-12-14). Baseten from baseten.co/pricing and Groq from console.groq.com (2026-11-27). Re-check before quoting.

## Reproduce

About 15 GPU-minutes, around $1 to $2. The first boot downloads about 61 GB of weights. `serve.py` uses the fp8 KV cache; delete that line to reproduce run 1.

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

Private mode, after one run of `serve.py` has cached the weights (about 4 GPU-minutes):

```bash
VLLM_API_KEY=<your key> python serve_private.py
```

It boots in the EU, logs the egress checks, sends 3 test requests, prints the results and shuts down. Add `--keep 600` to keep it serving for 10 minutes.

## Next experiments

1. ~~fp8 KV cache~~: done, see run 2.
2. Prefix caching with a shared system prompt: vLLM has it on by default, but this test's random prompts never reuse it. Real apps with a long shared system prompt could get input nearly free.
3. Speculative decoding (EAGLE3): faster per user. Check that total throughput rises too.
4. H200 (141 GB): more memory per dollar or less? Which matters more, $/hr or tok/s?
5. ~~Private, no-egress deployment~~: done, see private mode. Next: load-test it and price the EU premium.

## License

MIT
