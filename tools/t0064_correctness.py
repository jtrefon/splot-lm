"""T0064 CPU oracle, explicit-path guards and CUDA bitwise qualification.

The cross-process checks use the same matched-allocator protocol as training:
the reference child captures the same bounded pool but leaves it disabled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0064_common as common
import corpus_bridge_v4 as bridge
from experiment import seed_all
from splot.delta_graph import DeltaGraphPool
from splot.dense import segments
from splot.gdn import delta_chunk64, delta_scan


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


def mixed_batch(dataset, run):
    for row in run["history"][:64]:
        blocks = [dataset.read_block(i) for i in row["block_ids"]]
        inputs, _ = t52.collate(blocks, "cpu")
        plans, _ = segments(inputs[1], inputs[2], inputs[3],
                            (None,) * len(blocks))
        lengths = [len(ix) for runs in plans for ix, _ in runs]
        if any(length == 512 for length in lengths) \
                and any(length < 512 for length in lengths):
            return row["block_ids"], lengths
    raise RuntimeError("no mixed-length batch found")


def child(args):
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = common.load(args.config)
    plan = common.load(args.plan)
    run = common.load(args.order_run)
    if args.batch == "full":
        ids = run["history"][0]["block_ids"]
        batches = [ids] * args.updates
    elif args.batch == "mixed":
        ids, _ = mixed_batch(dataset, run)
        batches = [ids] * args.updates
    elif args.batch == "plan":
        batches = plan["block_ids"][args.offset:args.offset + args.updates]
    else:
        raise ValueError("unknown batch")
    if len(batches) != args.updates:
        raise RuntimeError("insufficient batches")
    t50.configure_cuda()
    model, family, optimizer, objective, identity = common.build(
        config, args.device, args.start_checkpoint)
    if family != "splot":
        raise RuntimeError("SPLOT-only correctness")
    model.train()
    pool = model.enable_delta_graph(
        length=args.graph_length, pool_size=args.pool_size,
        budget_bytes=int(args.budget_gib * 1024 ** 3))
    torch.cuda.synchronize(args.device)
    if args.arm == "ref":
        model.disable_delta_graph()
    losses = []
    for step, ids in enumerate(batches):
        blocks = [dataset.read_block(i) for i in ids]
        inputs, labels = t52.collate(blocks, args.device)
        losses.append(common.update(
            model, optimizer, objective, inputs, labels, args.device,
            graph_mode=args.arm == "cand"))
    snapshot = {
        "arm": args.arm, "batch": args.batch, "offset": args.offset,
        "updates": args.updates, "losses": losses,
        "digests": common.digests(model, optimizer, args.device),
        "pool": pool.stats(),
        "family": family,
        "checkpoint_identity": identity,
    }
    if args.save_checkpoint is not None:
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "rng": common.snapshot_rng(args.device), "step": args.updates,
            "config_sha256": common.sha(config),
            "manifest_sha256": dataset.manifest_sha256,
            "plan_sha256": common.sha(plan), "mode": args.arm,
        }
        common.t52.atomic_checkpoint(args.save_checkpoint, state)
        snapshot["checkpoint_keys"] = sorted(state)
        snapshot["checkpoint_model_keys"] = sorted(state["model"])
    common.write(args.snapshot, snapshot)
    print(json.dumps({key: snapshot[key] for key in (
        "arm", "batch", "offset", "updates", "losses", "digests")},
        indent=2)[:1200])


def run_child(args, mode, arm, batch, updates, *, offset=0,
              start_checkpoint=None, save_checkpoint=None, snapshot=None):
    snapshot = snapshot or args.out / f"child-{mode}-{arm}.json"
    command = [
        sys.executable, str(Path(__file__).resolve()), "--child",
        "--dataset-root", str(args.dataset_root),
        "--manifest-sha256", args.manifest_sha256,
        "--config", str(args.config), "--plan", str(args.plan),
        "--order-run", str(args.order_run), "--device", args.device,
        "--pool-size", str(args.pool_size),
        "--graph-length", str(args.graph_length),
        "--budget-gib", str(args.budget_gib),
        "--arm", arm, "--batch", batch, "--updates", str(updates),
        "--offset", str(offset), "--snapshot", str(snapshot),
    ]
    if start_checkpoint is not None:
        command += ["--start-checkpoint", str(start_checkpoint)]
    if save_checkpoint is not None:
        command += ["--save-checkpoint", str(save_checkpoint)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(Path(__file__).resolve().parents[1] / "src"), str(TOOLS)]))
    subprocess.run(command, check=True, env=env, cwd=Path(__file__).resolve().parents[1])
    return common.load(snapshot)


def guard_checks(args, config):
    t50.configure_cuda()
    seed_all(config["training"]["seed"])
    model, _, _, _, _ = t52.build(config, args.device)
    pool = model.enable_delta_graph(
        length=args.graph_length, pool_size=1,
        budget_bytes=int(args.budget_gib * 1024 ** 3),
        state_requires_grad=True)
    torch.cuda.synchronize(args.device)
    q = torch.randn(args.graph_length, 6, 64,
                    device=args.device).mul_(.2).requires_grad_()
    k = torch.randn(args.graph_length, 6, 64,
                    device=args.device).mul_(.2).requires_grad_()
    v = torch.randn(args.graph_length, 6, 64,
                    device=args.device).mul_(.2).requires_grad_()
    g = torch.rand(args.graph_length, 6,
                   device=args.device).mul_(-.01).requires_grad_()
    beta = torch.rand(args.graph_length, 6,
                      device=args.device).mul_(.5).requires_grad_()
    state = torch.randn(6, 64, 64,
                        device=args.device).mul_(.01).requires_grad_()
    pool.begin_step()
    reasons = {
        "supported": pool._guard(q, k, v, g, beta, state, True),
        "eval": pool._guard(q, k, v, g, beta, state, False),
        "shape": pool._guard(q[:256], k[:256], v[:256], g[:256], beta[:256],
                             state, True),
        "dtype": pool._guard(q.double(), k.double(), v.double(), g.double(),
                             beta.double(), state.double(), True),
    }
    with torch.no_grad():
        reasons["no_grad"] = pool._guard(q, k, v, g, beta, state, True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        reasons["autocast"] = pool._guard(q, k, v, g, beta, state, True)
    pool.abort_step()
    model.disable_delta_graph()
    pool.close()
    # Pool exhaustion and graph/eager exactness on a tiny one-slot pool.
    pool2 = model.enable_delta_graph(
        length=args.graph_length, pool_size=1,
        budget_bytes=int(args.budget_gib * 1024 ** 3),
        state_requires_grad=True)
    torch.cuda.synchronize(args.device)
    a = [x.detach().clone().requires_grad_()
         for x in (q, k, v, g, beta, state)]
    b = [x.detach().clone().requires_grad_() for x in a]
    pool2.begin_step()
    oa, sa = pool2(*a, training=True)
    ob, sb = pool2(*b, training=True)
    pool2.abort_step()
    exhaustion = {
        "output_finite": bool(torch.isfinite(oa).all()
                              and torch.isfinite(sa).all()),
        "graph_calls": pool2.stats()["graph_calls"],
        "fallback_calls": pool2.stats()["fallback_calls"],
        "fallback_reasons": pool2.stats()["fallback_reasons"],
    }
    exhaustion["passed"] = (exhaustion["output_finite"]
                            and exhaustion["graph_calls"] == 1
                            and exhaustion["fallback_calls"] == 1
                            and exhaustion["fallback_reasons"]
                            == {"pool_exhausted": 1})
    return {"guard_reasons": reasons,
            "supported_none": reasons["supported"] is None,
            "pool_exhaustion": exhaustion,
            "passed": (reasons["supported"] is None
                       and reasons["eval"] == "model_eval"
                       and reasons["shape"] == "qkv_shape_mismatch"
                       and reasons["dtype"] == "dtype_not_fp32"
                       and reasons["no_grad"] == "grad_disabled"
                       and reasons["autocast"] == "autocast"
                       and exhaustion["passed"])}


def parent(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("output must be empty")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = common.load(args.config)
    plan = common.load(args.plan)
    run = common.load(args.order_run)
    result = {"schema": "splot-t0064-correctness-v1",
              "cpu_oracle": oracle(),
              "guards": guard_checks(args, config)}
    # Cross-process matched-allocator checks.
    full_ref = run_child(args, "full", "ref", "full", 1)
    full_cand = run_child(args, "full", "cand", "full", 1)
    mixed_ref = run_child(args, "mixed", "ref", "mixed", 1)
    mixed_cand = run_child(args, "mixed", "cand", "mixed", 1)
    slots_ref = run_child(args, "slots", "ref", "full", 2)
    slots_cand = run_child(args, "slots", "cand", "full", 2)
    result["one_step_full"] = {
        "loss_bitwise": full_ref["losses"] == full_cand["losses"],
        "model_digest_equal": full_ref["digests"]["model"]
        == full_cand["digests"]["model"],
        "optimizer_digest_equal": full_ref["digests"]["optimizer"]
        == full_cand["digests"]["optimizer"],
        "rng_digest_equal": full_ref["digests"]["rng"]
        == full_cand["digests"]["rng"],
        "candidate_graph_calls": full_cand["pool"]["graph_calls"],
        "candidate_fallback_calls": full_cand["pool"]["fallback_calls"],
    }
    result["one_step_full"]["passed"] = all(
        result["one_step_full"][key] for key in
        ("loss_bitwise", "model_digest_equal", "optimizer_digest_equal",
         "rng_digest_equal"))
    result["mixed_fallback"] = {
        "loss_bitwise": mixed_ref["losses"] == mixed_cand["losses"],
        "model_digest_equal": mixed_ref["digests"]["model"]
        == mixed_cand["digests"]["model"],
        "optimizer_digest_equal": mixed_ref["digests"]["optimizer"]
        == mixed_cand["digests"]["optimizer"],
        "rng_digest_equal": mixed_ref["digests"]["rng"]
        == mixed_cand["digests"]["rng"],
        "graph_calls": mixed_cand["pool"]["graph_calls"],
        "fallback_calls": mixed_cand["pool"]["fallback_calls"],
        "fallback_reasons": mixed_cand["pool"]["fallback_reasons"],
    }
    result["mixed_fallback"]["passed"] = (
        all(result["mixed_fallback"][key] for key in
            ("loss_bitwise", "model_digest_equal",
             "optimizer_digest_equal", "rng_digest_equal"))
        and result["mixed_fallback"]["graph_calls"] > 0
        and result["mixed_fallback"]["fallback_calls"] > 0)
    result["slot_reuse"] = {
        "loss_bitwise": slots_ref["losses"] == slots_cand["losses"],
        "model_digest_equal": slots_ref["digests"]["model"]
        == slots_cand["digests"]["model"],
        "optimizer_digest_equal": slots_ref["digests"]["optimizer"]
        == slots_cand["digests"]["optimizer"],
        "rng_digest_equal": slots_ref["digests"]["rng"]
        == slots_cand["digests"]["rng"],
        "steps": slots_cand["pool"]["steps"],
        "graph_calls": slots_cand["pool"]["graph_calls"],
    }
    result["slot_reuse"]["passed"] = (
        all(result["slot_reuse"][key] for key in
            ("loss_bitwise", "model_digest_equal",
             "optimizer_digest_equal", "rng_digest_equal"))
        and result["slot_reuse"]["steps"] == 2
        and result["slot_reuse"]["graph_calls"] > 0)
    # Actual T0060 checkpoint continuation: 2 + 2 versus uninterrupted 4.
    checkpoint = args.checkpoint
    resume = {}
    for arm in ("ref", "cand"):
        uninterrupted = run_child(args, "ckpt4", arm, "plan", 4,
                                  start_checkpoint=checkpoint)
        first = run_child(args, "ckpt2", arm, "plan", 2,
                          start_checkpoint=checkpoint,
                          save_checkpoint=out / f"mid-{arm}.pt")
        finish = run_child(args, "ckptfinish", arm, "plan", 2, offset=2,
                           start_checkpoint=out / f"mid-{arm}.pt")
        resume[arm] = {
            "uninterrupted": uninterrupted["digests"],
            "resumed": finish["digests"],
            "model_digest_equal": uninterrupted["digests"]["model"]
            == finish["digests"]["model"],
            "optimizer_digest_equal": uninterrupted["digests"]["optimizer"]
            == finish["digests"]["optimizer"],
            "rng_digest_equal": uninterrupted["digests"]["rng"]
            == finish["digests"]["rng"],
            "first_two_losses": first["losses"],
            "checkpoint_keys": first.get("checkpoint_keys", []),
            "checkpoint_model_keys": first.get("checkpoint_model_keys", []),
        }
        resume[arm]["passed"] = (
            resume[arm]["model_digest_equal"]
            and resume[arm]["optimizer_digest_equal"]
            and resume[arm]["rng_digest_equal"])
    resume["reference_candidate_equal"] = (
        resume["ref"]["uninterrupted"] == resume["cand"]["uninterrupted"])
    resume["passed"] = (resume["ref"]["passed"]
                        and resume["cand"]["passed"]
                        and resume["reference_candidate_equal"])
    resume["graph_keys_absent"] = all(
        "delta_graph" not in key and "graph" not in key.lower()
        for key in resume["ref"]["checkpoint_model_keys"])
    resume["passed"] = resume["passed"] and resume["graph_keys_absent"]
    result["checkpoint_resume"] = resume
    result["test_blocks_read"] = False
    checks = [result["cpu_oracle"]["passed"], result["guards"]["passed"],
              result["one_step_full"]["passed"],
              result["mixed_fallback"]["passed"],
              result["slot_reuse"]["passed"],
              result["checkpoint_resume"]["passed"]]
    result["passed"] = all(checks)
    common.write(out / "correctness.json", result)
    print(json.dumps({key: result[key] for key in (
        "cpu_oracle", "guards", "one_step_full", "mixed_fallback",
        "slot_reuse", "checkpoint_resume", "passed")}, indent=2)[:8000])
    if not result["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--order-run", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--start-checkpoint", type=Path)
    parser.add_argument("--save-checkpoint", type=Path)
    parser.add_argument("--arm", choices=("ref", "cand"), default="ref")
    parser.add_argument("--batch", choices=("full", "mixed", "plan"),
                        default="full")
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pool-size", type=int, default=48)
    parser.add_argument("--graph-length", type=int, default=512)
    parser.add_argument("--budget-gib", type=float, default=16.0)
    args = parser.parse_args()
    if args.child:
        child(args)
    else:
        if args.out is None or args.checkpoint is None:
            parser.error("--out and --checkpoint required")
        parent(args)


if __name__ == "__main__":
    main()
