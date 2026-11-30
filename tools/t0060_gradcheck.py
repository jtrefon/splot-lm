"""T0060 gradient participation on final SPLOT checkpoints (no optimizer step)."""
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
import t0056_pretraining as t56
import t0058_diagnostics as t58
import corpus_bridge_v4 as bridge
import splot.moe as moe
from experiment import parameter_digest, seed_all


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", required=True,
                        help="SEED=PATH")
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    panel = load(args.panel)
    dataset = bridge.V4Dataset.open(Path(panel["dataset_root"]),
                                    panel["manifest_sha256"])
    blocks = [dataset.read_block(block_id) for block_id in panel["block_ids"][:8]]
    t56.set_reference_mode(False)
    t50.configure_cuda()
    results = {}
    for item in args.run_root:
        seed_text, path = item.split("=", 1)
        seed = int(seed_text)
        run_root = Path(path)
        run = load(run_root / "run.json")
        config = run["config"]
        seed_all(seed)
        model = t58.load_splot(config, run_root / "checkpoint-final.pt",
                               args.device)
        before = parameter_digest(model)
        model.train()
        model.zero_grad(set_to_none=True)
        inputs, labels = t52.collate(blocks, args.device)
        objective = t50.objective_for(config)
        output = objective(model, inputs, labels)
        output.total.backward()
        modules = {}
        for name, module in model.named_modules():
            if not isinstance(module, moe.SparseFFN):
                continue
            experts = []
            for index, expert in enumerate(module.experts):
                norms = [float(parameter.grad.norm()) for parameter in
                         expert.parameters() if parameter.grad is not None]
                experts.append({
                    "expert": index,
                    "grad_tensors": len(norms),
                    "grad_norm": sum(norms) if norms else 0.0,
                    "active": bool(norms) and any(norm > 0 for norm in norms),
                })
            shared = [float(parameter.grad.norm()) for parameter in
                      module.shared.parameters() if parameter.grad is not None]
            modules[name] = {
                "experts": experts,
                "active_experts": sum(1 for value in experts if value["active"]),
                "shared_grad_tensors": len(shared),
                "shared_grad_norm": sum(shared) if shared else 0.0,
            }
        after = parameter_digest(model)
        model.zero_grad(set_to_none=True)
        results[str(seed)] = {
            "modules": modules,
            "parameter_digest_before": before,
            "parameter_digest_after": after,
            "parameters_unchanged": before == after,
            "optimizer_step": False,
            "objective": float(output.total.detach()),
            "batch_blocks": [block["block_id"] for block in blocks],
            "active_expert_assignments": sum(
                value["active_experts"] for value in modules.values()),
            "expert_slots": sum(len(value["experts"])
                                for value in modules.values()),
        }
        print(json.dumps({seed: {
            "modules": {name: {"active": value["active_experts"],
                               "shared_grad_norm": value["shared_grad_norm"]}
                        for name, value in modules.items()},
            "parameters_unchanged": before == after,
        }}, indent=2), flush=True)
    write(Path(args.out) / "gradient-participation.json",
          {"schema": "splot-t0060-gradient-participation-v1", "seeds": results,
           "no_parameter_updates": all(value["parameters_unchanged"]
                                       for value in results.values()),
           "test_blocks_read": False})


if __name__ == "__main__":
    main()
