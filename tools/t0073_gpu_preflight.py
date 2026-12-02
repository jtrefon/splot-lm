"""T0073 GPU identity, mask and reinjection preflight (no learning arm)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0066_mtp_common as mtp
import t0073_common as common
import corpus_bridge_v4 as bridge
from experiment import seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("preflight output must be empty")
    identity = common.strict_load(args.preflight_dir / "identity.json")
    config_i0 = common.strict_load(args.preflight_dir / "config-I0-seed42.json")
    config_i1 = common.strict_load(args.preflight_dir / "config-I1-seed42.json")
    plan = common.strict_load(args.preflight_dir / "plan-seed42.json")["plan"]
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    t50.configure_cuda()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.5, torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats(args.device)
    mask = common.accounting_check(dataset, plan, count=2)
    blocks = [dataset.read_block(i) for i in plan[0]["block_ids"]]
    inputs, labels = t52.collate(blocks, args.device)
    # Reinjection arithmetic: h2 = .9*h1 + .1*z at the second pass.
    seed_all(42)
    model, family, _ = t50.build_model(config_i1, args.device)
    model.eval()
    z_values, h1_values, h2_inputs = [], [], []
    handle_z = model.prelude[-1].register_forward_hook(
        lambda module, inp, output: z_values.append(output[0].detach().clone()))
    handle_h = model.core[-1].n2.register_forward_hook(
        lambda module, inp, output: h1_values.append(inp[0].detach().clone()))
    handle_moe = model.core[-1].moe.register_forward_hook(
        lambda module, inp, output: h1_values.append(output[0].detach().clone()))
    handle_in = model.core[0].n1.register_forward_hook(
        lambda module, inp, output: h2_inputs.append(inp[0].detach().clone()))
    with torch.no_grad():
        model(*inputs, loops=2, readouts=(2,))
    handle_z.remove(); handle_h.remove(); handle_in.remove()
    if len(h1_values) < 4 or len(h2_inputs) < 2:
        raise RuntimeError(f"reinjection hooks captured z={len(z_values)} h={len(h1_values)} in={len(h2_inputs)}")
    z = z_values[0]
    h1 = h1_values[0] + h1_values[1]
    observed = h2_inputs[1]
    expected = .9 * h1 + .1 * z
    injection = {
        "a": .1,
        "max_abs_error": float((observed - expected).abs().max()),
        "allclose": bool(torch.allclose(observed, expected, atol=1e-6, rtol=1e-6)),
        "observed_norm": float(observed.norm()),
        "expected_norm": float(expected.norm()),
    }
    del model
    torch.cuda.empty_cache()
    # One actual A2 update per arm, fresh initialization, finite checks.
    steps = {}
    for arm, config in (("I0", config_i0), ("I1", config_i1)):
        seed_all(config["training"]["seed"])
        model, family, optimizer, policy, objective = t52.build(config, args.device)
        output, grads = mtp.step(model, optimizer, mtp.objective, inputs, labels,
                                 "A2", args.device)
        steps[arm] = {
            "family": family,
            "objective": float(output.total.detach()),
            "final_ntp": float(output.final_ntp.detach()),
            "offset2": float(output.offset2.detach()),
            "offset2_count": output.offset2_count,
            "grads": grads,
            "parameters": int(sum(p.numel() for p in model.parameters())),
        }
        del model, optimizer
        torch.cuda.empty_cache()
    result = {
        "schema": "splot-t0073-gpu-preflight-v1",
        "manifest_sha256": dataset.manifest_sha256,
        "mask_oracle": mask,
        "reinjection": injection,
        "one_step": steps,
        "passed": (mask["passed"] and injection["allclose"]
                   and steps["I0"]["grads"]["offset_tensors"] == 2
                   and steps["I1"]["grads"]["offset_tensors"] == 2
                   and steps["I0"]["grads"]["offset_finite"]
                   and steps["I1"]["grads"]["offset_finite"]),
        "test_blocks_read": False,
    }
    common.write_json(out / "preflight-gpu.json", result)
    print(json.dumps({k: result[k] for k in ("mask_oracle", "reinjection",
                                             "passed")}, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
