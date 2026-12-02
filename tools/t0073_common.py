"""T0073 shared identity, configuration and matched-plan helpers."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0066_mtp_common as mtp
import t0069_byte_accounting as acc
import corpus_bridge_v4 as bridge
from experiment import parameter_digest, seed_all, snapshot_rng
from pretraining_stream_v3 import canonical

MANIFEST = "5c49109c694b558db75b2ed6509cf971f502afe5f4d87af69ec1cc90e9c0bdef"
TOKENIZER = "4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc"
PANEL_RAW = "049912b4cb4958f1a99d72ae3a1589115bd5dc6d9db3d08ef783388872012d6f"
PANEL_CANON = "6bd8f6b695e780db8b13111526064e1234c2de63f2bb1468dd45c65a27772c20"
PANEL_BYTES = 44201
CONFIG_PIN = "3427b61eaa8bf388929ba1176ef4830729bcbb468402342b7dffee638dd0aca5"
PROMPTS_SHA = "8ad8c266f760c214db2d29b65e7f7d1f82dfd60e6d6675331c18ba3563be5824"
TARGET = 6_000_000
MAX = 6_010_000


def strict_load(path):
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError(f"duplicate JSON key: {key}")
            value[key] = item
        return value

    def bad(value):
        raise ValueError(f"nonfinite JSON constant: {value}")

    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=pairs, parse_constant=bad)


def raw_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True,
                              allow_nan=False) + "\n")
    tmp.replace(path)


def load_content(path):
    value = strict_load(path)
    return {str(key): int(item) for key, item in value.items()}


def derive_config(base_path, seed, arm):
    base = strict_load(base_path)
    if canonical_sha(base) != CONFIG_PIN:
        raise RuntimeError("base config canonical pin mismatch")
    config = copy.deepcopy(base)
    config["training"]["seed"] = seed
    config["training"]["mode"] = "A2"
    config["training"]["depth_weight"] = .25
    config["training"]["offset_weight"] = .25
    config["training"]["balance_weight"] = .01
    config["training"]["loops"] = 2
    config["recurrence"]["residual_scale"] = "unscaled"
    config["recurrence"]["depth_embedding"] = False
    config["recurrence"]["gdn_algorithm"] = "chunk64"
    config["recurrence"]["injection"] = "none" if arm == "I0" else "convex"
    config["recurrence"]["injection_strength"] = .1 if arm == "I0" else .20
    if config["training"].get("precision") != "fp32":
        raise RuntimeError("FP32 is required")
    return config


def plan_for(dataset, content, seed):
    schedule = dataset.schedule("train", 8, seed)
    plan, total, seen, batch = [], 0, set(), []
    for entry in schedule.epoch_order(0):
        batch.append(entry)
        if len(batch) < 8:
            continue
        ids = [item["block_id"] for item in batch]
        amount = sum(content[str(block_id)] for block_id in ids)
        if total + amount > MAX:
            break
        plan.append({"step": len(plan), "block_ids": ids,
                     "content_before": total, "content": amount,
                     "content_after": total + amount,
                     "epochs": [item["epoch"] for item in batch],
                     "repeats": [item["repeat"] for item in batch],
                     "groups": [item["group_id"] for item in batch]})
        total += amount
        for block_id in ids:
            if block_id in seen:
                raise RuntimeError("repeated block inside plan")
            seen.add(block_id)
        batch = []
    if not TARGET <= total <= MAX:
        raise RuntimeError(f"content target outside 6M envelope: {total}")
    return plan, total


def plan_summary(plan, total):
    blocks = [block for row in plan for block in row["block_ids"]]
    return {"steps": len(plan), "content_targets": total,
            "unique_blocks": len(set(blocks)), "block_uses": len(blocks),
            "repeated_blocks": len(blocks) - len(set(blocks)),
            "first": plan[0], "last": plan[-1],
            "order_sha256": hashlib.sha256(canonical(
                [row["block_ids"] for row in plan])).hexdigest()}


def panel_preflight(dataset, panel_path, prompts_path):
    raw = raw_sha(panel_path)
    value = strict_load(panel_path)
    canon = canonical_sha(value)
    if raw != PANEL_RAW or canon != PANEL_CANON:
        raise RuntimeError(f"panel identity mismatch raw={raw} canonical={canon}")
    if Path(panel_path).stat().st_size != PANEL_BYTES:
        raise RuntimeError("panel size mismatch")
    if value.get("manifest_sha256") != dataset.manifest_sha256:
        raise RuntimeError("panel manifest mismatch")
    block_ids = value.get("block_ids")
    if not isinstance(block_ids, list) or len(block_ids) != 160 or len(set(block_ids)) != 160:
        raise RuntimeError("panel must contain 160 unique blocks")
    selected = [row["block_id"] for row in value["blocks"]]
    if selected != block_ids:
        raise RuntimeError("panel block order mismatch")
    validation = {row["block_id"] for row in dataset.iter_blocks("validation")}
    if not set(block_ids) <= validation:
        raise RuntimeError("panel contains non-validation block")
    if raw_sha(prompts_path) != PROMPTS_SHA:
        raise RuntimeError("T0072 prompt file hash mismatch")
    prompts = strict_load(prompts_path)
    prompt_rows = prompts["old_prompts"] + prompts["new_prompts"]
    checked = 0
    for row in prompt_rows:
        block = dataset.read_block(row["block_id"])
        values = [block["input_ids"][i] for i in row.get("run_indices", [])]
        # Frozen prompt rows do not publish run indices; verify the stored
        # token hash by recovering the longest 512-token run exactly as T0072.
        from splot.dense import segments
        inputs, _ = t52.collate([block], "cpu")
        plans, _ = segments(inputs[1], inputs[2], inputs[3], (None,))
        runs = sorted(((len(ix), ix) for ix, _ in plans[0]), reverse=True)
        if not runs:
            raise RuntimeError("prompt block lacks a valid run")
        tokens = [block["input_ids"][i] for i in runs[0][1]][:512]
        digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        if digest != row["token_sha256"]:
            raise RuntimeError(f"prompt token hash mismatch: {row['block_id']}")
        checked += 1
    return {"panel_raw_sha256": raw, "panel_canonical_sha256": canon,
            "panel_bytes": Path(panel_path).stat().st_size,
            "panel_blocks": len(block_ids), "validation_membership": True,
            "prompt_file_sha256": raw_sha(prompts_path),
            "prompt_token_hashes_checked": checked,
            "prompt_count": len(prompt_rows)}


def pair_identity(configs, seed):
    """Build both arms from the same seed and compare initial state digests."""
    digests = {}
    for arm in ("I0", "I1"):
        seed_all(seed)
        model, family, _ = t50.build_model(configs[arm], "cpu")
        digests[arm] = {"family": family,
                        "model": parameter_digest(model),
                        "parameters": int(sum(p.numel() for p in model.parameters()))}
        del model
    digests["model_equal"] = digests["I0"]["model"] == digests["I1"]["model"]
    digests["parameters_equal"] = digests["I0"]["parameters"] == digests["I1"]["parameters"]
    digests["passed"] = digests["model_equal"] and digests["parameters_equal"]
    return digests


def accounting_check(dataset, plan, count=4):
    blocks = [dataset.read_block(i) for row in plan[:count] for i in row["block_ids"]]
    special = {0, 1, 2, 3, 4, 5, 6, 7}
    totals = {1: {"content_labels": 0, "content_bytes": 0, "invalid": 0,
                  "unexpected": 0}, 2: {"content_labels": 0, "content_bytes": 0,
                                        "invalid": 0, "unexpected": 0}}
    for block in blocks:
        for offset in (1, 2):
            item = acc.account_block(block, offsets=(offset,), special_ids=special)[offset]
            totals[offset]["content_labels"] += item["content_labels"]
            totals[offset]["content_bytes"] += item["content_bytes"]
            totals[offset]["invalid"] += item["invalid_labels"]
            totals[offset]["unexpected"] += item["unexpected_ignored"]
            if item["invalid_labels"] or item["unexpected_ignored"]:
                raise RuntimeError(f"mask accounting failure offset {offset}")
    return {"blocks": len(blocks), "offsets": {str(k): v for k, v in totals.items()},
            "passed": all(v["invalid"] == 0 and v["unexpected"] == 0
                          for v in totals.values())}
