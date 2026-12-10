"""T0090/009 task-owned actual CUDA I0/M0/C0 learning helpers.

Wraps the reviewed SPLOT model, conditional-memory component, strict /006
M0 trainer and frozen T0092 ordered schedule.  It does not change baseline
defaults, corpus data, tokenizer or historical evidence.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0090_common as t90
import t0092_common as t92
from experiment import parameter_digest, seed_all
from optimizers import (build_optimizer, optimizer_state_inventory)
from pretraining_stream import IGNORE
from splot import DenseConfig, RecurrentConfig
from splot.allocation_control import (C0_HIDDEN1, C0_HIDDEN2,
                                      C0_PARAMETERS, SPLOTCapacityLM)
from splot.conditional_memory import SparseRowAdamW
from splot.m0_training import M0Trainer
from splot.sparse import SPLOTLM
from splot.splot_memory import SPLOTMemoryLM

TASK = "T0090"
ATTEMPT = "009"
ARMS = ("I0", "M0", "C0")
MANIFEST = t92.MANIFEST
PLAN = t92.PLAN
ORDERED = t92.ORDERED
TOKENIZER = t92.TOKENIZER
MASK = t92.MASK
SEED = 42
BATCH_BLOCKS = t92.BATCH_BLOCKS
ACCUM_STEPS = t92.ACCUM_STEPS
SEQUENCE_LENGTH = t92.SEQUENCE_LENGTH
CLIP = 1.0
MILESTONES = t92.MILESTONES
SCHEMA = "splot-t0090-learning-run-v1"
LONG_PROBE_MIN_DOCUMENT_TOKENS = 256
CAPABILITY_SPLITS = ("dev", "held")


class T0090LearningError(RuntimeError):
    pass


def load(path):
    return t92.load(path)


def write(path, value):
    return t92.write(path, value)


def sha(value):
    return t92.sha(value)


def sha_file(path):
    return t92.sha_file(path)


def canonical(value):
    return t92.canonical(value)


def append_jsonl(path, row, *, sync_now=False):
    return t92.append_jsonl(path, row, sync_now=sync_now)


def read_jsonl(path):
    return t92.read_jsonl(path)


def load_config(path):
    return t92.load_config(path)


def config_sha(config):
    return t92.config_sha(config)


def memory_config(config):
    return t90.memory_config(config)


def _memory_enabled(config):
    value = config.get("memory")
    return isinstance(value, dict) and value.get("enabled") is True


def build_model(config, arm, device, *, seed=None):
    """Fresh arm construction with one shared pre-module RNG stream.

    Every arm consumes the identical common prelude/core/coda initialization
    before M0 or C0 creates its extra module, so common tensors are exact.
    The default seed is the frozen training seed in the config; T0090/009
    configs carry seed 42, so their historical semantics are unchanged.
    """
    if arm not in ARMS:
        raise T0090LearningError(f"unsupported arm: {arm}")
    if seed is None:
        seed = int(config.get("training", {}).get("seed", SEED))
    seed_all(seed)
    dense = DenseConfig(**config["dense"])
    recurrence = RecurrentConfig(dense=dense, **config["recurrence"])
    common = {
        "expert_intermediate": config.get("expert_intermediate"),
        "pass_routers": config.get("pass_routers", 1),
    }
    if arm in ("I0", "M0"):
        if config.get("model_family", "splot") != "splot":
            raise T0090LearningError("I0/M0 require SPLOT")
    if arm == "I0":
        model = SPLOTLM(recurrence, **common)
    elif arm == "M0":
        if not _memory_enabled(config):
            raise T0090LearningError("M0 requires an enabled memory config")
        model = SPLOTMemoryLM(recurrence, memory_config=memory_config(config),
                              **common)
    else:
        control = config.get("control", {})
        hidden1 = int(control.get("hidden1", C0_HIDDEN1))
        hidden2 = int(control.get("hidden2", C0_HIDDEN2))
        model = SPLOTCapacityLM(recurrence, hidden1=hidden1,
                                hidden2=hidden2, **common)
        if model.control.parameter_count() != C0_PARAMETERS:
            raise T0090LearningError("C0 parameter identity mismatch")
    return model.to(device)


def build_optimizers(model, config):
    base, policy = build_optimizer(model, config["training"])
    memory = getattr(model, "memory", None)
    if memory is None:
        sparse = None
    else:
        sparse = SparseRowAdamW(
            memory.table,
            lr=config["training"].get("memory_lr", 0.003),
            betas=tuple(config["training"].get("memory_betas", (0.9, 0.999))),
            eps=config["training"].get("memory_eps", 1e-8),
            weight_decay=config["training"].get("memory_weight_decay", 0.0))
    return base, sparse, policy


def build_trainer(model, config):
    training = config["training"]
    return M0Trainer(
        model, *build_optimizers(model, config)[:2],
        mode=training["mode"], loops=training["loops"],
        depth_weight=training["depth_weight"],
        offset_weight=training["offset_weight"],
        balance_weight=training["balance_weight"],
        accumulation=ACCUM_STEPS, base_clip=CLIP)


def collate(blocks, device):
    return t92.collate(blocks, device)


def make_schedule(stream, plan):
    return t92.make_schedule(stream, plan)


def iter_updates(schedule, start=0):
    return t92.iter_updates(schedule, start)


def configure_cuda(device, allocator_fraction):
    return t92.configure_cuda(device, allocator_fraction)


def sync(device):
    return t92.sync(device)


def model_parameters(model):
    return t92.count_parameters(model)


def _tensor_digest(state):
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def common_state(model, arm, *, reference_keys=None):
    """Digest the common model keys only, excluding M0/C0 extra modules."""
    state = model.state_dict()
    if reference_keys is None:
        reference_keys = [key for key in state
                          if not key.startswith("memory.")
                          and not key.startswith("control.")]
    missing = set(reference_keys) - set(state)
    if missing:
        raise T0090LearningError(f"missing common keys: {sorted(missing)[:4]}")
    selected = {key: state[key] for key in reference_keys}
    extras = sorted(set(state) - set(reference_keys))
    return {
        "digest": _tensor_digest(selected),
        "keys": len(reference_keys),
        "extras": extras,
        "arm": arm,
    }


def arm_inventory(model, arm):
    memory = getattr(model, "memory", None)
    control = getattr(model, "control", None)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters()
                    if parameter.requires_grad)
    inventory = {
        "arm": arm,
        "model_class": type(model).__name__,
        "parameters": parameters,
        "trainable": trainable,
        "table_parameters": (memory.table_parameter_count()
                             if memory is not None else 0),
        "table_bytes": (memory.table_parameter_count()
                        * memory.table.element_size()
                        if memory is not None else 0),
        "control_parameters": (control.parameter_count()
                               if control is not None else 0),
        "control_active_linear_macs_per_token": (
            control.active_linear_macs_per_token()
            if control is not None else 0),
        "memory_linear_macs_per_token": 99_073 if memory is not None else 0,
    }
    if memory is not None:
        inventory["memory_config_id"] = model.memory_addresser.config_id
        inventory["memory_table_shape"] = list(memory.table.shape)
    return inventory


def capability_cases(tokenizer):
    import t0092_capability as t92cap
    return t92cap._patched_cases(tokenizer)


def score_capability(model, arm, config, tokenizer, cases, cases_sha, *,
                     split, source_commit, checkpoint_sha256,
                     checkpoint_bytes, device="cpu"):
    import t0092_capability as t92cap
    if split not in CAPABILITY_SPLITS:
        raise T0090LearningError("only dev/held probes are allowed")
    engine = t92cap.adapter.CheckpointAdapter(
        model, tokenizer,
        checkpoint_sha256=checkpoint_sha256,
        config_sha256=config_sha(config), source_commit=source_commit,
        split=split, model_id=f"T0090-{arm}", loops=2, device=device,
        checkpoint_kind="trained", checkpoint_bytes=checkpoint_bytes)
    report = engine.run_cases(cases, split=split)
    aggregate = t92cap._aggregate(report, cases)
    aggregate["cases_sha256"] = cases_sha
    aggregate["source_commit"] = source_commit
    aggregate["arm"] = arm
    rows = []
    by_id = {case["case_id"]: case for case in cases}
    for prediction in report.get("predictions", []):
        case = by_id[prediction["case_id"]]
        score = prediction["candidate_scores"][case["answer_choice_id"]]
        content_bytes = len(case["answer_text"].encode("utf-8"))
        content_nll = -float(score["content_sum_logprob"])
        eos_nll = -float(score["eos_logprob"])
        nll = content_nll + eos_nll
        choice_bytes = {
            choice["choice_id"]: len(choice["text"].encode("utf-8"))
            for choice in case["choices"]}
        # Private numeric candidate detail supports the predeclared
        # content-only/EOS-only/length diagnostics.  It is never published;
        # the primary correctness definition above is unchanged.
        candidates = []
        for choice_id in sorted(prediction["candidate_scores"]):
            candidate = prediction["candidate_scores"][choice_id]
            candidates.append({
                "choice_id": choice_id,
                "content_sum_logprob": float(
                    candidate["content_sum_logprob"]),
                "eos_logprob": float(candidate["eos_logprob"]),
                "candidate_token_count": int(
                    candidate["candidate_token_count"]),
                "target_count_including_eos": int(
                    candidate["target_count_including_eos"]),
                "content_bytes": choice_bytes.get(choice_id),
            })
        rows.append({
            "case_id_sha256": hashlib.sha256(
                case["case_id"].encode("utf-8")).hexdigest(),
            "task": case["task"],
            "language": case["language"],
            "pair_role": case["pair_role"],
            "split": split,
            "correct": prediction["choice_id"] == case["answer_choice_id"],
            "answer_choice_id": case["answer_choice_id"],
            "predicted_choice_id": prediction["choice_id"],
            "answer_nll": nll,
            "answer_content_nll": content_nll,
            "answer_eos_nll": eos_nll,
            "answer_content_bytes": content_bytes,
            "candidate_scores": candidates,
        })
    return aggregate, rows


def capability_aggregate_extra(rows):
    """Aggregate frozen probe rows without publishing case detail."""
    by_task = {}
    for row in rows:
        entry = by_task.setdefault(row["task"], {
            "cases": 0, "correct": 0, "nll": 0.0, "bytes": 0})
        entry["cases"] += 1
        entry["correct"] += int(row["correct"])
        entry["nll"] += row["answer_nll"]
        entry["bytes"] += row["answer_content_bytes"]
    for entry in by_task.values():
        entry["accuracy"] = entry["correct"] / entry["cases"]
        entry["answer_bpb"] = (entry["nll"]
                               / (t92.math.log(2) * entry["bytes"])
                               if entry["bytes"] else None)
    long_rows = [row for row in rows
                 if row["task"] == "context_distance"
                 and row["pair_role"] == "far"]
    long_entry = {
        "cases": len(long_rows),
        "correct": sum(1 for row in long_rows if row["correct"]),
        "nll": sum(row["answer_nll"] for row in long_rows),
        "bytes": sum(row["answer_content_bytes"] for row in long_rows),
        "rule": "held authored context_distance/far candidates",
    }
    long_entry["accuracy"] = (long_entry["correct"] / long_entry["cases"]
                              if long_entry["cases"] else None)
    long_entry["answer_bpb"] = (
        long_entry["nll"] / (t92.math.log(2) * long_entry["bytes"])
        if long_entry["bytes"] else None)
    return {
        "by_task": by_task,
        "long_distance_probe": long_entry,
        "retrieval_cases": {
            task: by_task.get(task)
            for task in ("retrieval", "copy_vs_retrieval",
                         "context_distance")},
        "learned_capability_claim": False,
        "raw_text_published": False,
        "per_token_values_retained": False,
    }


def long_document_probe_name():
    return ("validation content BPB on blocks with at least one document "
            f">= {LONG_PROBE_MIN_DOCUMENT_TOKENS} valid tokens")


def capability_transition(first, second):
    """Private case transition counts; rows are hashed only."""
    a = {row["case_id_sha256"]: row for row in first}
    b = {row["case_id_sha256"]: row for row in second}
    if set(a) != set(b):
        raise T0090LearningError("capability case identity mismatch")
    counts = {"correct_to_correct": 0, "correct_to_wrong": 0,
              "wrong_to_correct": 0, "wrong_to_wrong": 0}
    by_task = {}
    for key, left in a.items():
        right = b[key]
        name = ("correct" if left["correct"] else "wrong") + "_to_" + (
            "correct" if right["correct"] else "wrong")
        counts[name] += 1
        cell = by_task.setdefault(left["task"], {
            "correct_to_correct": 0, "correct_to_wrong": 0,
            "wrong_to_correct": 0, "wrong_to_wrong": 0})
        cell[name] += 1
    return {"cases": len(a), "counts": counts, "by_task": by_task}


def build_eval_model(config, arm, device):
    return build_model(config, arm, device)


def rng_digest(device):
    import random
    payload = {
        "torch_cpu": torch.get_rng_state().numpy().tobytes().hex(),
        "python": repr(random.getstate()),
    }
    if torch.device(device).type == "cuda":
        payload["cuda"] = torch.cuda.get_rng_state(
            torch.device(device)).cpu().numpy().tobytes().hex()
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def state_tensor_digest(value):
    """Stable digest for nested optimizer/sparse state dictionaries."""
    digest = hashlib.sha256()

    def feed(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor")
            digest.update(str(tuple(tensor.shape)).encode("ascii"))
            digest.update(str(tensor.dtype).encode("ascii"))
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item, key=str):
                digest.update(str(key).encode("utf-8"))
                feed(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(b"seq")
            for entry in item:
                feed(entry)
        else:
            digest.update(repr(item).encode("utf-8"))

    feed(value)
    return digest.hexdigest()


def checkpoint_identity(path):
    return {"path": Path(path).name,
            "sha256": sha_file(path), "bytes": Path(path).stat().st_size}
