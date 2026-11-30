"""Measured GDN block-size scan; documents rejected faster variants.

This is a diagnostic, not a candidate. It shows that 128/256/512-token
triangular blocks reduce forward/backward time but change arithmetic enough
that the Muon optimizer step exceeds the T0054 1e-5 relative-L2 gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0054_pretraining as t54
from pretraining_stream_v3 import V3Dataset


def relative(left, right):
    return float((left - right).norm()) / max(float(right.norm()), 1e-12)


def make_chunk(size):
    import splot.gdn as gdn

    def run(q, k, v, g, beta, state):
        outputs = []
        current = state
        for start in range(0, q.shape[0], size):
            end = min(start + size, q.shape[0])
            out, current = gdn.delta_chunk(
                q[start:end], k[start:end], v[start:end], g[start:end],
                beta[start:end], current)
            outputs.append(out)
        return torch.cat(outputs, dim=0), current
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    import splot.gdn as gdn
    dataset = V3Dataset.open(args.dataset_root, args.manifest_sha256)
    dataset.verify_all_shards()
    config = json.loads(args.config.read_text())
    t50.configure_cuda()
    t54.set_dispatch_reference()
    t54.set_gdn_exact(False)
    t50.seed_all(config["training"]["seed"])
    model, _, _, _, objective = t54.t52.build(config, args.device)
    schedule = dataset.schedule("train", args.batch_size,
                                config["training"]["seed"])
    ids, blocks, _ = schedule.batch(0)
    inputs, labels = t54.t52.collate(blocks, args.device)
    original = gdn.delta_chunk64
    captured = []

    def capture(*args, **kwargs):
        if not captured:
            captured.append(tuple(x.detach().clone().requires_grad_()
                                  for x in args))
        return original(*args, **kwargs)

    gdn.delta_chunk64 = capture
    model.train()
    model.zero_grad(set_to_none=True)
    output = objective(model, inputs, labels)
    output.total.backward()
    torch.cuda.synchronize()
    gdn.delta_chunk64 = original
    q, k, v, g, beta, state = captured[0]

    def run_delta(fn):
        args = [x.detach().clone().requires_grad_() for x in captured[0]]
        out, final = fn(*args)
        (out.square().mean() + final.square().mean()).backward()
        return out.detach(), final.detach(), [x.grad.detach() for x in args]

    ref_out, ref_state, ref_grads = run_delta(original)
    # Reference post-step state for the full-model optimizer gate.
    t50.seed_all(config["training"]["seed"])
    reference_step_model, _, reference_step_optimizer, _, reference_objective = \
        t54.t52.build(config, args.device)
    reference_step_model.load_state_dict({key: value.detach().clone()
                                          for key, value in model.state_dict().items()})
    reference_step_optimizer.zero_grad(set_to_none=True)
    reference_objective(reference_step_model, inputs, labels).total.backward()
    reference_step_optimizer.step()
    reference_step_state = {key: value.detach().clone()
                            for key, value in reference_step_model.state_dict().items()}
    variants = {"64": original, "128": make_chunk(128),
                "256": make_chunk(256), "512": make_chunk(512)}
    scan = {}
    for name, fn in variants.items():
        out, final, grads = run_delta(fn)
        for _ in range(2):
            run_delta(fn)
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            run_delta(fn)
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end) / 1000.0)
        scan[name] = {
            "output_max_abs": float((out - ref_out).abs().max()),
            "state_max_abs": float((final - ref_state).abs().max()),
            "q_grad_max_abs": float((grads[0] - ref_grads[0]).abs().max()),
            "min_delta_seconds": min(times),
            "mean_delta_seconds": sum(times) / len(times),
        }
        # Full-model one-step numerical/optimizer gate.
        if name != "64":
            t50.seed_all(config["training"]["seed"])
            candidate, _, candidate_optimizer, _, candidate_objective = \
                t54.t52.build(config, args.device)
            candidate.load_state_dict({key: value.detach().clone()
                                       for key, value in model.state_dict().items()})
            gdn.delta_chunk64 = fn
            candidate_optimizer.zero_grad(set_to_none=True)
            candidate_loss = candidate_objective(candidate, inputs, labels)
            candidate_loss.total.backward()
            candidate_grads = t54._grads(candidate)
            ref_grads_full = t54._grads(model)
            grad_rel = max(relative(candidate_grads[key], ref_grads_full[key])
                           for key in ref_grads_full)
            candidate_optimizer.step()
            step_rel = max(relative(candidate.state_dict()[key].float(),
                                    reference_step_state[key].float())
                           for key in reference_step_state)
            scan[name]["full_grad_relative_l2_max"] = grad_rel
            scan[name]["optimizer_step_relative_l2_max"] = step_rel
            scan[name]["step_gate_1e-5"] = step_rel <= 1e-5
            gdn.delta_chunk64 = original

    report = {"schema": "splot-t0054-gdn-block-scan-v1",
              "config_sha256": t54.sha(config),
              "manifest_sha256": dataset.manifest_sha256,
              "batch_size": args.batch_size, "block_id": ids[0],
              "variants": scan,
              "selected": "64 (redundant-identity removal only)",
              "note": ("Larger blocks are faster but fail the optimizer-step "
                       "gate; they are diagnostic, not the candidate."),
              "test_blocks_read": False}
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps(scan, indent=2))


if __name__ == "__main__":
    main()
