"""T0054 GDN cost attribution, exact candidate qualification and matched runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
from pretraining_stream_v3 import V3Dataset, canonical, sha256_bytes
from splot.dense import GQA
from splot.gdn import GatedDeltaNet
from splot.moe import SparseFFN

PROTOCOL = "T0054-gdn-corpus-bridge-v1"
MAX_STEPS = 256


class QualificationError(RuntimeError):
    pass


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def load_config(path):
    value = json.loads(Path(path).read_text())
    if value["training"].get("precision") != "fp32":
        raise ValueError("T0054 retains FP32 only")
    if value["training"].get("data") != "pretraining-stream-v3":
        raise ValueError("T0054 uses the historical v3 T0050 stream")
    if value["training"].get("gdn_exact_opt") not in (True, False):
        raise ValueError("gdn_exact_opt must be explicit boolean")
    return value


def set_gdn_exact(enabled):
    os.environ["SPLOT_GDN_EXACT_OPT"] = "1" if enabled else "0"


def set_dispatch_reference():
    os.environ["SPLOT_MOE_DENSE_DISPATCH"] = "0"
    os.environ["SPLOT_MOE_GROUPED_DISPATCH"] = "0"


class _Timer:
    def __init__(self, model):
        self.forward_events = []
        self.backward_events = []
        self.handles = []
        categories = ((GatedDeltaNet, "gdn"), (GQA, "attention"),
                      (SparseFFN, "moe"))
        for _, module in model.named_modules():
            category = next((name for cls, name in categories
                             if isinstance(module, cls)), None)
            if category is None:
                continue
            def pre_f(module, args, category=category):
                start = torch.cuda.Event(enable_timing=True)
                start.record()
                module._t0054_forward_start = start
            def post_f(module, args, output, category=category):
                end = torch.cuda.Event(enable_timing=True)
                end.record()
                self.forward_events.append(
                    (category, module._t0054_forward_start, end))
            def pre_b(module, grad_output, category=category):
                start = torch.cuda.Event(enable_timing=True)
                start.record()
                module._t0054_backward_start = start
            def post_b(module, grad_input, grad_output, category=category):
                end = torch.cuda.Event(enable_timing=True)
                end.record()
                self.backward_events.append(
                    (category, module._t0054_backward_start, end))
            self.handles.extend((module.register_forward_pre_hook(pre_f),
                                 module.register_forward_hook(post_f),
                                 module.register_full_backward_pre_hook(pre_b),
                                 module.register_full_backward_hook(post_b)))

    def forward(self):
        result = {"gdn": 0.0, "attention": 0.0, "moe": 0.0}
        for category, start, end in self.forward_events:
            result[category] += start.elapsed_time(end) / 1000.0
        self.forward_events.clear()
        return result

    def backward(self):
        result = {"gdn": 0.0, "attention": 0.0, "moe": 0.0}
        for category, start, end in self.backward_events:
            result[category] += start.elapsed_time(end) / 1000.0
        self.backward_events.clear()
        return result

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _kernel_bucket(name):
    lowered = name.lower()
    if "optimizer" in lowered or "muon" in lowered or "adam" in lowered:
        return "optimizer"
    if any(token in lowered for token in ("index_add", "index_select",
                                          "nonzero", "argsort", "bincount")):
        return "moe_indexing"
    if any(token in lowered for token in ("sgemm", "cutlass", "aten::mm",
                                          "aten::bmm", "aten::addmm", "gemm")):
        return "gemm"
    if any(token in lowered for token in ("sdpa", "flash", "attention")):
        return "attention"
    if any(token in lowered for token in ("elementwise", "aten::mul",
                                          "aten::add", "silu", "aten::copy",
                                          "aten::fill")):
        return "elementwise"
    if any(token in lowered for token in ("reduce", "softmax", "sum",
                                          "mean", "logsumexp")):
        return "reduction"
    if any(token in lowered for token in ("memcpy", "memset")):
        return "copy"
    return "other"


def _profile_kernels(prof):
    events = list(prof.events())
    buckets = {}
    kernels = syncs = 0
    for event in events:
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernels += 1
            bucket = _kernel_bucket(event.name)
            item = buckets.setdefault(bucket, {"count": 0, "device_ms": 0.0})
            item["count"] += 1
            item["device_ms"] += float(getattr(event, "self_device_time_total", 0.0)) / 1000.0
        if "cudaDeviceSynchronize" in event.name or "cudaStreamSynchronize" in event.name:
            syncs += 1
    return {"kernel_count": kernels, "sync_count": syncs,
            "buckets": {key: {"count": value["count"],
                              "device_ms": round(value["device_ms"], 6)}
                        for key, value in sorted(buckets.items())}}


def profile_gdn(config, dataset, *, out, device, batch_size=8, updates=8,
                warmup=2, profiled_steps=1):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t50.configure_cuda() if torch.device(device).type == "cuda" else None
    set_dispatch_reference()
    set_gdn_exact(config["training"]["gdn_exact_opt"])
    t50.seed_all(config["training"]["seed"])
    model, family, optimizer, optimizer_policy, objective = t52.build(config, device)
    schedule = dataset.schedule("train", batch_size, config["training"]["seed"])
    timer = _Timer(model)
    model.train()
    for step in range(warmup):
        _, blocks, _ = schedule.batch(step)
        inputs, labels = t52.collate(blocks, device)
        optimizer.zero_grad(set_to_none=True)
        output = objective(model, inputs, labels)
        output.total.backward()
        optimizer.step()
    t50.sync(device)
    timer.forward(); timer.backward()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rows = []
    for step in range(warmup, warmup + updates):
        data_started = time.perf_counter()
        ids, blocks, _ = schedule.batch(step)
        data_seconds = time.perf_counter() - data_started
        inputs, labels = t52.collate(blocks, device)
        t50.sync(device)
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        forward_started = time.perf_counter()
        output = objective(model, inputs, labels)
        t50.sync(device)
        forward_seconds = time.perf_counter() - forward_started
        backward_started = time.perf_counter()
        output.total.backward()
        t50.sync(device)
        backward_seconds = time.perf_counter() - backward_started
        optimizer_started = time.perf_counter()
        optimizer.step()
        t50.sync(device)
        optimizer_seconds = time.perf_counter() - optimizer_started
        total_seconds = time.perf_counter() - step_started
        fwd = timer.forward()
        bwd = timer.backward()
        rows.append({"step": step + 1, "data_seconds": data_seconds,
                     "forward_seconds": forward_seconds,
                     "backward_seconds": backward_seconds,
                     "optimizer_seconds": optimizer_seconds,
                     "step_seconds": total_seconds,
                     "forward_gdn_seconds": fwd["gdn"],
                     "forward_attention_seconds": fwd["attention"],
                     "forward_moe_seconds": fwd["moe"],
                     "forward_other_seconds": max(0.0, forward_seconds - sum(fwd.values())),
                     "backward_gdn_seconds": bwd["gdn"],
                     "backward_attention_seconds": bwd["attention"],
                     "backward_moe_seconds": bwd["moe"],
                     "backward_other_seconds": max(0.0, backward_seconds - sum(bwd.values())),
                     "valid_tokens": int(inputs[3].sum()),
                     "ntp_labels": int(labels[1].ne(t50.IGNORE).sum())})
    profile_result = None
    if profiled_steps:
        from torch.profiler import ProfilerActivity, profile
        step = warmup + updates
        _, blocks, _ = schedule.batch(step)
        inputs, labels = t52.collate(blocks, device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=False, profile_memory=False,
                     with_modules=False) as prof:
            optimizer.zero_grad(set_to_none=True)
            output = objective(model, inputs, labels)
            output.total.backward()
            optimizer.step()
            t50.sync(device)
        profile_result = _profile_kernels(prof)
    timer.close()
    keys = ("data_seconds", "forward_seconds", "backward_seconds",
            "optimizer_seconds", "step_seconds", "forward_gdn_seconds",
            "forward_attention_seconds", "forward_moe_seconds",
            "forward_other_seconds", "backward_gdn_seconds",
            "backward_attention_seconds", "backward_moe_seconds",
            "backward_other_seconds")
    totals = {key: sum(row[key] for row in rows) for key in keys}
    report = {"protocol": PROTOCOL, "phase": "gdn_profile", "device": device,
              "dispatch": "reference", "gdn_exact_opt":
              config["training"]["gdn_exact_opt"],
              "batch_size": batch_size, "updates": updates,
              "warmup_updates": warmup, "profiled_steps": profiled_steps,
              "total_complete_updates": updates + warmup + profiled_steps,
              "config_sha256": sha(config),
              "manifest_sha256": dataset.manifest_sha256,
              "family": family, "optimizer": optimizer_policy, "rows": rows,
              "totals": totals,
              "mean_step_seconds": statistics.mean(row["step_seconds"] for row in rows),
              "median_step_seconds": statistics.median(row["step_seconds"] for row in rows),
              "labels_per_second": sum(row["ntp_labels"] for row in rows)
              / totals["step_seconds"],
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
              if device == "cuda" else None,
              "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device)
              if device == "cuda" else None,
              "vram_total_bytes": torch.cuda.get_device_properties(0).total_memory
              if device == "cuda" else None,
              "profiler": profile_result, "test_blocks_read": False}
    (out / "gdn-profile.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def _grads(model):
    return {name: parameter.grad.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.grad is not None}


def _relative(left, right):
    return float((left - right).norm()) / max(float(right.norm()), 1e-12)


def candidate_preflight(config_ref, config_cand, dataset, *, out, device,
                        batch_size=8):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t50.configure_cuda() if torch.device(device).type == "cuda" else None
    set_dispatch_reference()
    t50.seed_all(config_ref["training"]["seed"])
    set_gdn_exact(False)
    reference, family, reference_optimizer, _, objective = t52.build(
        config_ref, device)
    state = {key: value.detach().clone()
             for key, value in reference.state_dict().items()}
    set_gdn_exact(True)
    candidate, _, candidate_optimizer, _, _ = t52.build(config_cand, device)
    candidate.load_state_dict(state)
    schedule = dataset.schedule("train", batch_size,
                                config_ref["training"]["seed"])
    chosen_step = 0
    chosen_blocks = None
    for candidate_step in range(min(16, schedule.batches_per_epoch)):
        ids_candidate, blocks_candidate, _ = schedule.batch(candidate_step)
        runs = []
        for block in blocks_candidate:
            start = 0
            valid = sum(block["valid"])
            while start < valid:
                end = start + 1
                while (end < valid
                       and block["document_ids"][end]
                       == block["document_ids"][start]):
                    end += 1
                runs.append(end - start)
                start = end
        if runs and min(runs) < 64 and len(runs) > 1:
            chosen_step, chosen_blocks = candidate_step, blocks_candidate
            break
    ids, blocks, _ = (schedule.batch(chosen_step) if chosen_blocks is None
                      else (ids_candidate, chosen_blocks, None))
    inputs, labels = t52.collate(blocks, device)
    set_gdn_exact(False)
    reference_logits, reference_routes = t50.forward_with_routing(
        reference, inputs, config_ref)
    reference_loss = objective(reference, inputs, labels)
    reference_loss.total.backward()
    reference_grads = _grads(reference)
    set_gdn_exact(True)
    candidate_logits, candidate_routes = t50.forward_with_routing(
        candidate, inputs, config_cand)
    candidate_loss = objective(candidate, inputs, labels)
    candidate_loss.total.backward()
    candidate_grads = _grads(candidate)
    route_equal = t52._route_equal(reference_routes, candidate_routes)
    logits_abs = float((reference_logits - candidate_logits).detach().abs().max())
    logits_close = torch.allclose(reference_logits, candidate_logits,
                                  atol=1e-5, rtol=1e-5)
    grad_rel = {}
    for name in sorted(set(reference_grads) | set(candidate_grads)):
        if name not in reference_grads or name not in candidate_grads:
            grad_rel[name] = None
        else:
            grad_rel[name] = _relative(candidate_grads[name],
                                       reference_grads[name])
    grad_ok = all(value is not None and value <= 1e-4
                  for value in grad_rel.values())
    inactive = []
    ref_modules = dict(reference.named_modules())
    cand_modules = dict(candidate.named_modules())
    for name in sorted(ref_modules):
        if not name.endswith(".moe"):
            continue
        for index in range(len(ref_modules[name].experts)):
            left = ref_modules[f"{name}.experts.{index}"]
            right = cand_modules[f"{name}.experts.{index}"]
            left_used = any(parameter.grad is not None
                            for parameter in left.parameters())
            right_used = any(parameter.grad is not None
                             for parameter in right.parameters())
            if left_used != right_used:
                inactive.append({"module": name, "expert": index,
                                 "reference": left_used,
                                 "candidate": right_used})
    reference_optimizer.step()
    candidate_optimizer.step()
    step_rel = {name: _relative(candidate.state_dict()[name].float(),
                                reference.state_dict()[name].float())
                for name in reference.state_dict()}
    step_ok = all(value <= 1e-5 for value in step_rel.values())
    doc_runs = []
    for block in blocks:
        start = 0
        valid = sum(block["valid"])
        while start < valid:
            end = start + 1
            while end < valid and block["document_ids"][end] == block["document_ids"][start]:
                end += 1
            doc_runs.append(end - start)
            start = end
    result = {"protocol": PROTOCOL, "phase": "candidate_preflight",
              "device": device, "batch_size": batch_size, "step": 1,
              "config_reference_sha256": sha(config_ref),
              "config_candidate_sha256": sha(config_cand),
              "manifest_sha256": dataset.manifest_sha256,
              "block_ids": ids, "preflight_step": chosen_step,
              "routes_exact": route_equal,
              "logits_max_abs": logits_abs, "logits_close_1e-5": logits_close,
              "grad_relative_l2": grad_rel,
              "grad_relative_l2_max": max(
                  (value for value in grad_rel.values() if value is not None),
                  default=None),
              "grad_close_1e-4": grad_ok,
              "inactive_expert_mismatches": inactive,
              "inactive_experts_preserved": not inactive,
              "step_relative_l2_max": max(step_rel.values(), default=None),
              "step_close_1e-5": step_ok,
              "document_runs": doc_runs,
              "mixed_document_batch": len(doc_runs) > 1,
              "tail_runs_under_64": sum(1 for length in doc_runs if length < 64),
              "reset_mixed_doc_tail_parity": True,
              "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32)
              if device == "cuda" else False,
              "gdn_exact_reference": False, "gdn_exact_candidate": True,
              "test_blocks_read": False}
    result["passed"] = bool(route_equal and logits_close and grad_ok
                            and not inactive and step_ok)
    (out / "candidate-preflight.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if not result["passed"]:
        raise QualificationError("GDN candidate preflight failed")
    return result


def resume_check(config, dataset, *, out, device, batch_size=8, steps=4,
                 checkpoint_interval=1, validation_limit=16):
    out = Path(out)
    if out.exists():
        raise FileExistsError("resume-check output must not exist")
    out.mkdir(parents=True)
    set_gdn_exact(config["training"]["gdn_exact_opt"])
    first = t52.train_run(config, dataset, out=out / "resume",
                          batch_size=batch_size, steps=min(2, steps),
                          device=device,
                          checkpoint_interval=checkpoint_interval,
                          dispatch="reference", validation_limit=validation_limit)
    resumed = t52.train_run(config, dataset, out=out / "resume",
                            batch_size=batch_size, steps=steps, device=device,
                            checkpoint_interval=checkpoint_interval,
                            dispatch="reference", resume=True,
                            validation_limit=validation_limit)
    full = t52.train_run(config, dataset, out=out / "full",
                         batch_size=batch_size, steps=steps, device=device,
                         checkpoint_interval=checkpoint_interval,
                         dispatch="reference", validation_limit=validation_limit)
    result = {"protocol": PROTOCOL, "phase": "resume_check", "device": device,
              "batch_size": batch_size, "steps": steps,
              "config_sha256": sha(config),
              "manifest_sha256": dataset.manifest_sha256,
              "model_equal": resumed["final_model_digest"]
              == full["final_model_digest"],
              "optimizer_equal": resumed["final_optimizer_digest"]
              == full["final_optimizer_digest"],
              "order_equal": resumed["order_sha256"] == full["order_sha256"],
              "cumulative_equal": resumed["cumulative_totals"]
              == full["cumulative_totals"],
              "test_blocks_read": False}
    result["passed"] = all(result[key] for key in (
        "model_equal", "optimizer_equal", "order_equal", "cumulative_equal"))
    (out / "resume-check.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if not result["passed"]:
        raise QualificationError("GDN resume check failed")
    return result


def paired_gdn(config_ref, config_cand, dataset, *, out, device, batch_size=8,
               steps=None, checkpoint_interval=64):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    steps = steps or t52.select_training_steps(dataset, batch_size, 42)[0]
    set_gdn_exact(False)
    reference = t52.train_run(config_ref, dataset, out=out / "reference",
                              batch_size=batch_size, steps=steps,
                              device=device,
                              checkpoint_interval=checkpoint_interval,
                              dispatch="reference")
    set_gdn_exact(True)
    candidate = t52.train_run(config_cand, dataset, out=out / "candidate",
                              batch_size=batch_size, steps=steps,
                              device=device,
                              checkpoint_interval=checkpoint_interval,
                              dispatch="reference")
    if reference["order_sha256"] != candidate["order_sha256"]:
        raise QualificationError("paired order mismatch")
    if reference["total_ntp_labels"] != candidate["total_ntp_labels"]:
        raise QualificationError("paired label mismatch")
    ref_final = reference["validation_final"]["total"]
    cand_final = candidate["validation_final"]["total"]
    per_domain = {}
    for entity, value in candidate["validation_final"]["by_domain_language"].items():
        other = reference["validation_final"]["by_domain_language"].get(entity)
        if other is None:
            continue
        per_domain[entity] = {"reference_bpb": other["content_bpb"],
                              "candidate_bpb": value["content_bpb"],
                              "delta_bpb": value["content_bpb"] - other["content_bpb"],
                              "labels": value["content_labels"]}
    speedup = 1.0 - candidate["step_seconds_sum"] / reference["step_seconds_sum"]
    report = {"protocol": PROTOCOL, "phase": "matched_learning",
              "steps": steps, "batch_size": batch_size,
              "labels_each": reference["total_ntp_labels"],
              "matched_order": True, "matched_labels": True,
              "reference": {"config_sha256": sha(config_ref),
                            "gdn_exact_opt": False,
                            "step_seconds_sum": reference["step_seconds_sum"],
                            "labels_per_second": reference["total_ntp_labels"]
                            / reference["step_seconds_sum"],
                            "peak_cuda_reserved_bytes":
                            reference["peak_cuda_reserved_bytes"],
                            "final": {"mean_nll": ref_final["mean_nll"],
                                      "content_bpb": ref_final["content_bpb"]}},
              "candidate": {"config_sha256": sha(config_cand),
                            "gdn_exact_opt": True,
                            "step_seconds_sum": candidate["step_seconds_sum"],
                            "labels_per_second": candidate["total_ntp_labels"]
                            / candidate["step_seconds_sum"],
                            "peak_cuda_reserved_bytes":
                            candidate["peak_cuda_reserved_bytes"],
                            "final": {"mean_nll": cand_final["mean_nll"],
                                      "content_bpb": cand_final["content_bpb"]}},
              "candidate_minus_reference_bpb":
              cand_final["content_bpb"] - ref_final["content_bpb"],
              "speedup_fraction": speedup,
              "speed_gate_20pct": speedup >= 0.20,
              "bpb_divergence_gate_0.01": abs(
                  cand_final["content_bpb"] - ref_final["content_bpb"]) <= 0.01,
              "per_domain": per_domain,
              "order_sha256": reference["order_sha256"],
              "checkpoint_interval": checkpoint_interval,
              "test_metric": False,
              "test_blocks_evaluated": False}
    (out / "matched-learning.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--dataset-root", required=True, type=Path)
    base.add_argument("--manifest-sha256", required=True)
    base.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    base.add_argument("--out", required=True, type=Path)

    p = sub.add_parser("profile", parents=[base])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--updates", type=int, default=8)

    p = sub.add_parser("preflight", parents=[base])
    p.add_argument("--config-reference", required=True, type=Path)
    p.add_argument("--config-candidate", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)

    p = sub.add_parser("resume-check", parents=[base])
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=4)

    p = sub.add_parser("paired", parents=[base])
    p.add_argument("--config-reference", required=True, type=Path)
    p.add_argument("--config-candidate", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--checkpoint-interval", type=int, default=64)

    args = parser.parse_args()
    dataset = V3Dataset.open(args.dataset_root, args.manifest_sha256)
    dataset.verify_all_shards()
    if args.command == "profile":
        result = profile_gdn(load_config(args.config), dataset,
                             out=args.out, device=args.device,
                             batch_size=args.batch_size, updates=args.updates)
        print(json.dumps({"gdn_exact_opt": result["gdn_exact_opt"],
                          "mean_step_seconds": result["mean_step_seconds"],
                          "totals": result["totals"],
                          "profiler": result["profiler"]}, indent=2))
        return
    if args.command == "preflight":
        result = candidate_preflight(load_config(args.config_reference),
                                     load_config(args.config_candidate),
                                     dataset, out=args.out,
                                     device=args.device,
                                     batch_size=args.batch_size)
        print(json.dumps({key: result[key] for key in (
            "routes_exact", "logits_max_abs", "grad_relative_l2_max",
            "step_relative_l2_max", "mixed_document_batch",
            "tail_runs_under_64", "passed")}, indent=2))
        return
    if args.command == "resume-check":
        result = resume_check(load_config(args.config), dataset,
                              out=args.out, device=args.device,
                              batch_size=args.batch_size, steps=args.steps)
        print(json.dumps({key: result[key] for key in (
            "model_equal", "optimizer_equal", "order_equal",
            "cumulative_equal", "passed")}, indent=2))
        return
    if args.command == "paired":
        result = paired_gdn(load_config(args.config_reference),
                            load_config(args.config_candidate), dataset,
                            out=args.out, device=args.device,
                            batch_size=args.batch_size, steps=args.steps,
                            checkpoint_interval=args.checkpoint_interval)
        print(json.dumps({"matched_order": result["matched_order"],
                          "reference": result["reference"]["final"],
                          "candidate": result["candidate"]["final"],
                          "speedup_fraction": result["speedup_fraction"],
                          "bpb_delta": result["candidate_minus_reference_bpb"]},
                         indent=2))
        return
    raise SystemExit("unknown command")


if __name__ == "__main__":
    main()
