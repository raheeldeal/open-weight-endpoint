"""
One open-weight model, one GPU, one OpenAI-compatible endpoint.

    modal secret create inference-api-key VLLM_API_KEY=<pick-a-long-random-string>
    modal deploy serve.py          # prints the public URL
    modal app stop gpt-oss-endpoint   # kill switch

Model: openai/gpt-oss-120b (117B params, MoE, ~5B active per token).
Fit check: weights ship in MXFP4 (~4.25 bits/param) = ~61 GB. H100 has 80 GB.
That leaves ~12 GB for KV cache = how many conversations fit at once = how much batching you get.
Compare: DeepSeek-V3/V4 (671B) needs ~8 H100/H200s. Same code, gpu="H200:8", ~$40/hr.
"""
import os
import subprocess

import modal

MODEL = "openai/gpt-oss-120b"
GPU = "H100:1"
PORT = 8000
MINUTES = 60

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.18.1", "huggingface_hub[hf_transfer]==0.36.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})  # avoids OOM from memory fragmentation while repacking MXFP4 weights at load
)

# Weights (~61 GB) download once into a volume; later cold starts skip the download.
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App("gpt-oss-endpoint")


@app.function(
    image=image,
    gpu=GPU,
    secrets=[modal.Secret.from_name("inference-api-key")],
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
    scaledown_window=5 * MINUTES,  # GPU shuts off after 5 idle minutes: worst-case idle bill ~$0.36
    timeout=60 * MINUTES,
    max_containers=1,  # never rent a second H100: bounds spend and keeps this a one-GPU experiment
)
@modal.concurrent(max_inputs=256)  # let up to 256 requests share the GPU so vLLM can batch them
@modal.web_server(port=PORT, startup_timeout=30 * MINUTES)
def serve():
    cmd = [
        "vllm", "serve", MODEL,
        "--served-model-name", "gpt-oss-120b",
        "--host", "0.0.0.0", "--port", str(PORT),
        "--api-key", os.environ["VLLM_API_KEY"],  # requests need: Authorization: Bearer <key>
        "--tensor-parallel-size", "1",
        "--max-model-len", "16384",            # smaller cap = more KV room for batching
        "--gpu-memory-utilization", "0.92",
        "--async-scheduling",
        "--kv-cache-dtype", "fp8",            # run 2: 8-bit KV cache, ~2x room for active conversations
        # Next levers (see README): speculative decoding, H200. Remove the fp8 line above to reproduce run 1.
    ]
    print(" ".join(c if c != os.environ["VLLM_API_KEY"] else "***" for c in cmd))
    subprocess.Popen(cmd)
