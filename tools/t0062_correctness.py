"""T0062 CPU oracle, CUDA bitwise step and candidate-mode resume checks."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0062_delta_graph as graph
import corpus_bridge_v4 as bridge
from experiment import restore_rng, seed_all, snapshot_rng
from splot.gdn import delta_chunk64, delta_scan


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def oracle():
    torch.manual_seed(19)
    t, h, d = 37, 2, 4
    args = [torch.randn(t, h, d, dtype=torch.float64) * .2,
            torch.randn(t, h, d, dtype=torch.float64) * .2,
            torch.randn(t, h, d, dtype=torch.float64) * .2,
            -torch.rand(t, h, dtype=torch.float64) * .01,
            torch.rand(t, h, dtype=torch.float64) * .5,
            torch.randn(h, d, d, dtype=torch.float64) * .01]
    values = {}
    for name, function in (("scan", delta_scan), ("chunk64", delta_chunk64)):
        inputs = [x.clone().requires_grad_() for x in args]
        out, state = function(*inputs)
        (out.square().mean() + state.square().mean()).backward()
        values[name] = (out.detach(), state.detach(),
                        [x.grad.detach() for x in inputs])
    scan, chunk = values["scan"], values["chunk64"]
    passed = (torch.allclose(scan[0], chunk[0], atol=1e-10, rtol=1e-10)
              and torch.allclose(scan[1], chunk[1], atol=1e-10, rtol=1e-10)
              and all(torch.allclose(a, b, atol=1e-10, rtol=1e-10)
                      for a, b in zip(scan[2], chunk[2])))
    return {
        "sequence": t, "heads": h, "dim": d, "dtype": "float64",
        "output_max_abs": float((scan[0] - chunk[0]).abs().max()),
        "state_max_abs": float((scan[1] - chunk[1]).abs().max()),
        "grad_max_abs": max(float((a - b).abs().max())
                            for a, b in zip(scan[2], chunk[2])),
        "passed": passed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--order-run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pool-size", type=int, default=48)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = load(args.config)
    order = load(args.order_run)
    block_ids = [row["block_ids"] for row in order["history"][:4]]
    blocks = [[dataset.read_block(i) for i in row] for row in block_ids]
    t50.configure_cuda()

    def build():
        seed_all(config["training"]["seed"])
        model, _, optimizer, _, objective = t52.build(config, args.device)
        model.train()
        return model, optimizer, objective

    def snapshot(model, optimizer):
        return {
            "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
            "optimizer": copy.deepcopy(optimizer.state_dict()),
            "rng": snapshot_rng(args.device),
        }

    def restore(model, optimizer, state):
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        restore_rng(state["rng"])

    def update(model, optimizer, objective, step, grads=False):
        inputs, labels = t52.collate(blocks[step], args.device)
        optimizer.zero_grad(set_to_none=True)
        output = objective(model, inputs, labels)
        output.total.backward()
        values = ({name: p.grad.detach().clone()
                   for name, p in model.named_parameters() if p.grad is not None}
                  if grads else None)
        optimizer.step()
        return float(output.total.detach()), values

    def pool_for(model, optimizer, objective, step):
        state = snapshot(model, optimizer)
        restore(model, optimizer, state)
        update(model, optimizer, objective, step)
        torch.cuda.synchronize(args.device)
        pool = graph.enable(length=512, heads=config["dense"]["q_heads"],
                            dim=config["dense"]["head_dim"],
                            pool_size=args.pool_size, device=args.device)
        restore(model, optimizer, state)
        restore_rng(state["rng"])
        torch.cuda.synchronize(args.device)
        return pool, state

    # One-step reference vs candidate.
    model, optimizer, objective = build()
    initial = snapshot(model, optimizer)
    restore(model, optimizer, initial)
    reference_loss, reference_grads = update(model, optimizer, objective, 0, grads=True)
    reference = snapshot(model, optimizer)
    restore(model, optimizer, initial)
    pool, initial = pool_for(model, optimizer, objective, 0)
    pool.begin_step()
    candidate_loss, candidate_grads = update(model, optimizer, objective, 0, grads=True)
    candidate = snapshot(model, optimizer)
    one_step = {
        "loss_reference": reference_loss,
        "loss_candidate": candidate_loss,
        "loss_bitwise": reference_loss == candidate_loss,
        "grad_max_abs": max(float((reference_grads[k] - candidate_grads[k]).abs().max())
                            for k in reference_grads),
        "model_digest_equal": t52.state_digest(reference["model"])
        == t52.state_digest(candidate["model"]),
        "optimizer_digest_equal": t52.state_digest(reference["optimizer"])
        == t52.state_digest(candidate["optimizer"]),
        "rng_digest_equal": t52.rng_digest(reference["rng"])
        == t52.rng_digest(candidate["rng"]),
        "candidate": pool.stats(),
    }
    one_step["passed"] = (one_step["loss_bitwise"]
                          and one_step["grad_max_abs"] == 0.0
                          and one_step["model_digest_equal"]
                          and one_step["optimizer_digest_equal"]
                          and one_step["rng_digest_equal"])
    graph.disable(pool.original)

    # Candidate-mode exact resume: 2 + 2 vs uninterrupted 4.
    model, optimizer, objective = build()
    pool, initial = pool_for(model, optimizer, objective, 0)
    for step in range(4):
        pool.begin_step()
        update(model, optimizer, objective, step)
    uninterrupted = snapshot(model, optimizer)
    graph.disable(pool.original)

    model, optimizer, objective = build()
    pool, initial = pool_for(model, optimizer, objective, 0)
    for step in (0, 1):
        pool.begin_step()
        update(model, optimizer, objective, step)
    middle = snapshot(model, optimizer)
    graph.disable(pool.original)

    model, optimizer, objective = build()
    restore(model, optimizer, middle)
    pool, _ = pool_for(model, optimizer, objective, 2)
    for step in (2, 3):
        pool.begin_step()
        update(model, optimizer, objective, step)
    resumed = snapshot(model, optimizer)
    graph.disable(pool.original)
    resume = {
        "model_digest_equal": t52.state_digest(resumed["model"])
        == t52.state_digest(uninterrupted["model"]),
        "optimizer_digest_equal": t52.state_digest(resumed["optimizer"])
        == t52.state_digest(uninterrupted["optimizer"]),
        "rng_digest_equal": t52.rng_digest(resumed["rng"])
        == t52.rng_digest(uninterrupted["rng"]),
    }
    resume["passed"] = all(resume.values())
    result = {
        "schema": "splot-t0062-correctness-v1",
        "cpu_oracle": oracle(),
        "cuda_one_step_bitwise": one_step,
        "candidate_resume": resume,
        "test_blocks_read": False,
    }
    write(out / "correctness.json", result)
    print(json.dumps(result, indent=2))
    if not (result["cpu_oracle"]["passed"] and one_step["passed"] and resume["passed"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
