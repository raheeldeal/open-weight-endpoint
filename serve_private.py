"""
Private mode: the same gpt-oss-120b endpoint, but the GPU container can't reach the internet.

    python serve_private.py              # boot, prove egress is blocked, send 3 test requests, shut down
    python serve_private.py --keep 600   # same, then keep serving for 600 s and print the URL

Needs the weights already cached by one run of serve.py (they load offline from that volume).

Why a Sandbox and not the web endpoint in serve.py:
Modal's Functions have block_network=True, but it removes the network card entirely, so the web
endpoint can't start (OSError: No such device). Sandboxes take an outbound allowlist instead, and
still accept inbound traffic through a TLS tunnel. We allow outbound traffic only to TEST-NET-1
(192.0.2.0/24), a reserved block that never routes anywhere: in effect, no outbound internet.

What else changes vs serve.py:
- Weights load offline (HF_HUB_OFFLINE=1). gpt-oss's tokenizer vocab is baked into the image,
  because it normally downloads at startup.
- region pins where the GPU runs (data residency). Modal charges more for pinned regions.
- At boot the container tries to reach huggingface.co and example.com and logs the result: the proof.
"""
import argparse
import json
import os
import time
import urllib.request

import modal

MODEL = "openai/gpt-oss-120b"
GPU = "H100"
PORT = 8000
REGION = "eu"                 # data residency: the GPU, and every prompt it sees, stays in the EU
OUTBOUND_ALLOW = ["192.0.2.0/24"]  # TEST-NET-1: reserved, unroutable. Nothing real is reachable.

TIKTOKEN_DIR = "/tiktoken"
TIKTOKEN_BASE = "https://openaipublic.blob.core.windows.net/encodings"

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.18.1", "huggingface_hub[hf_transfer]==0.36.0")
    # Download the tokenizer vocab at build time (the build has internet; the running container won't)
    .run_commands(
        f"mkdir -p {TIKTOKEN_DIR}",
        f"python -c \"import urllib.request as u; "
        f"[u.urlretrieve('{TIKTOKEN_BASE}/'+f, '{TIKTOKEN_DIR}/'+f) for f in ('o200k_base.tiktoken','cl100k_base.tiktoken')]\"",
    )
    .env({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",  # same OOM fix as serve.py
        "HF_HUB_OFFLINE": "1",            # never call the Hugging Face API; cached weights only
        "TRANSFORMERS_OFFLINE": "1",
        "TIKTOKEN_ENCODINGS_BASE": TIKTOKEN_DIR,
        "VLLM_NO_USAGE_STATS": "1",       # vLLM's anonymous usage ping, off
        "DO_NOT_TRACK": "1",
    })
)

EGRESS_CHECK = """
import socket, urllib.request
for url in ("https://huggingface.co", "https://example.com"):
    try:
        urllib.request.urlopen(url, timeout=5)
        print(f"EGRESS CHECK {url}: REACHABLE (network is NOT blocked)", flush=True)
    except Exception as e:
        print(f"EGRESS CHECK {url}: BLOCKED ({type(e).__name__}: {e})", flush=True)
try:
    socket.create_connection(("1.1.1.1", 443), timeout=5)
    print("EGRESS CHECK 1.1.1.1:443 (raw IP, skips DNS): REACHABLE (network is NOT blocked)", flush=True)
except Exception as e:
    print(f"EGRESS CHECK 1.1.1.1:443 (raw IP, skips DNS): BLOCKED ({type(e).__name__}: {e})", flush=True)
"""

VLLM_CMD = (
    f"vllm serve {MODEL} --served-model-name gpt-oss-120b --host 0.0.0.0 --port {PORT} "
    "--api-key \"$VLLM_API_KEY\" --max-model-len 16384 --gpu-memory-utilization 0.92 "
    "--async-scheduling --kv-cache-dtype fp8"
)


def wait_healthy(url, timeout_s=1800):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            if urllib.request.urlopen(f"{url}/health", timeout=10).status == 200:
                return time.time() - t0
        except Exception:
            pass
        time.sleep(10)
    raise TimeoutError("server never became healthy")


def chat(url, key, text):
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps({"model": "gpt-oss-120b", "max_tokens": 120,
                         "messages": [{"role": "user", "content": text}]}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]["content"]


def main(keep_s: int):
    key = os.environ["VLLM_API_KEY"]  # the same key you stored in the inference-api-key secret
    app = modal.App.lookup("gpt-oss-private", create_if_missing=True)
    sb = modal.Sandbox.create(
        "bash", "-c", f"python -c '{EGRESS_CHECK}' && exec {VLLM_CMD}",
        app=app, image=image, gpu=GPU, region=REGION,
        outbound_cidr_allowlist=OUTBOUND_ALLOW,
        encrypted_ports=[PORT],
        secrets=[modal.Secret.from_name("inference-api-key")],
        volumes={"/root/.cache/huggingface": modal.Volume.from_name("huggingface-cache"),
                 "/root/.cache/vllm": modal.Volume.from_name("vllm-cache", create_if_missing=True)},
        timeout=45 * 60,
    )
    try:
        url = sb.tunnels()[PORT].url
        print(f"sandbox {sb.object_id} booting in region {REGION}")
        print(f"ready after {wait_healthy(url):.0f} s")
        for q in ["In one sentence, what is data residency?", "What is 17 * 23?", "Name one EU country."]:
            print(f"Q: {q}\nA: {chat(url, key, q).strip()[:300]}\n")
        if keep_s:
            print(f"serving at {url} for {keep_s} s")
            time.sleep(keep_s)
    finally:
        sb.terminate()
        print("sandbox terminated")
        out = sb.stdout.read()
        print("\n".join(l for l in out.splitlines() if "EGRESS CHECK" in l))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--keep", type=int, default=0, help="seconds to keep serving after the demo")
    main(p.parse_args().keep)
