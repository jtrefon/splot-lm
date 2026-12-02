"""T0078 forced-dispatch kernel inventory and profiler attribution."""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0073_common as t73
from splot.attention_backend import attach_attention_backend, available_backends, detach_attention_backend

warnings.filterwarnings("ignore")


def top_kernels(prof):
    rows = [{"name": event.key, "count": event.count,
             "device_time_us": float(event.self_device_time_total)}
            for event in prof.key_averages()
            if event.self_device_time_total > 0]
    return sorted(rows, key=lambda row: -row["device_time_us"])[:8]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("dispatch output must be empty")
    t50.configure_cuda()
    torch.cuda.set_per_process_memory_fraction(.5, torch.cuda.current_device())
    result = {"schema": "splot-t0078-dispatch-v1",
              "inventory": available_backends(), "kernels": {}}
    q = torch.randn(2, 6, 17, 64, device="cuda")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    for name in ("EFFICIENT_ATTENTION", "MATH"):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            with sdpa_kernel([getattr(SDPBackend, name)]):
                torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            torch.cuda.synchronize()
        result["kernels"][name] = top_kernels(prof)
    config = t73.strict_load(args.config)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model, _, _ = t50.build_model(config, "cuda")
    model.load_state_dict(state["model"])
    model.eval()
    tokens = torch.arange(1, 129, device="cuda")[None, :]
    doc = torch.zeros_like(tokens)
    pos = torch.arange(128, device="cuda")[None, :]
    valid = torch.ones_like(tokens, dtype=torch.bool)
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            model(tokens, doc, pos, valid, loops=2, readouts=(2,), use_cache=True)
            torch.cuda.synchronize()
        result["kernels"]["reference_prefill128"] = top_kernels(prof)
    attach_attention_backend(model, backend="tiled")
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            model(tokens, doc, pos, valid, loops=2, readouts=(2,), use_cache=True)
            torch.cuda.synchronize()
        result["kernels"]["tiled_prefill128"] = top_kernels(prof)
    detach_attention_backend(model)
    result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated("cuda")
    t73.write_json(out / "dispatch.json", result)
    print(json.dumps(result, indent=2)[:8000])


if __name__ == "__main__":
    main()
