"""T0089 attempt-002 checkpoint identity, optimizer and W4 codec audit.

Loads the preserved local P/F/L 12M/24M arms and the T0082 I0 6M/12M/24M
checkpoints read-only.  Verifies file hashes against the original local
artifact inventory, native A2/config/order identity, common initial weights,
optimizer partition inventory, and exact W4 pack/dequantized restore.  No
checkpoint is modified.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0089_common as common
import t0050_pretraining as t50
from experiment import parameter_digest
from splot.qat import (deployed_state, select_expert_qat, unpack_packed)

PTQ_POLICY = {
    "enabled": True,
    "policy": "w4a32_group64_expert_only",
    "version": 1,
    "group_size": 64,
    "selection": "routed_experts",
    "total_updates": 1,
    "switch_update": 1,
}


def load_json(path):
    return json.loads(Path(path).read_text())


def canonical_sha(value):
    return common.sha256_bytes(common.canonical(value))


def state_digest(model):
    return parameter_digest(model)


def optimizer_audit(state, model):
    optimizer = state.get("optimizer")
    if not isinstance(optimizer, dict):
        return {"present": False}
    expected_names = {name for name, _ in model.named_parameters()}
    partition = optimizer.get("partition", {})
    groups = partition.get("groups", {})
    group_names = set()
    counts = {}
    for name, group in groups.items():
        entries = group.get("entries", [])
        counts[name] = {"count": group.get("count"), "numel": group.get("numel"),
                        "entries": len(entries)}
        group_names.update(entry["name"] for entry in entries)
    state_counts = {name: len(optimizer.get(name, {}).get("state", {}))
                    for name in ("muon", "adamw")}
    finite = True
    tensor_count = 0
    for name in ("muon", "adamw"):
        for value in optimizer.get(name, {}).get("state", {}).values():
            for item in value.values():
                if isinstance(item, torch.Tensor):
                    tensor_count += 1
                    finite = finite and bool(torch.isfinite(item).all())
    return {
        "present": True,
        "keys": sorted(optimizer),
        "adapter_version": optimizer.get("adapter_version"),
        "partition_version": partition.get("version"),
        "inventory_numel": partition.get("inventory_numel"),
        "parameter_count": partition.get("parameter_count"),
        "model_numel": sum(parameter.numel() for parameter in model.parameters()),
        "model_parameter_count": len(list(model.parameters())),
        "groups": counts,
        "group_names_equal_model": group_names == expected_names,
        "state_counts": state_counts,
        "state_finite": finite,
        "state_tensor_count": tensor_count,
        "partition_sha256": canonical_sha(partition),
    }


def codec_audit(model):
    before = state_digest(model)
    master_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters())
    qat_state = select_expert_qat(model, PTQ_POLICY)
    payload, metadata = qat_state.pack()
    decoded = qat_state.deployed_weights(payload)
    unpacked = unpack_packed(payload)
    expected_names = {item["name"] for item in qat_state.selected}
    decoded_match = set(decoded) == expected_names
    dequant_match = set(unpacked["tensors"]) == expected_names
    shape_match = all(tuple(unpacked["tensors"][name]["shape"])
                      == tuple(decoded[name].shape)
                      for name in expected_names)
    selected_numel = sum(item["numel"] for item in qat_state.selected)
    with deployed_state(model, qat_state, payload):
        pass
    after = state_digest(model)
    return {
        "selected_tensors": len(qat_state.selected),
        "selected_numel": selected_numel,
        "selected_master_bytes": selected_numel * 4,
        "whole_master_bytes": master_bytes,
        "packed_bytes": len(payload),
        "packed_sha256": common.sha256_bytes(payload),
        "packed_vs_selected_master_ratio": (len(payload) / (selected_numel * 4)
                                            if selected_numel else None),
        "packed_vs_whole_master_ratio": (len(payload) / master_bytes
                                         if master_bytes else None),
        "decoded_inventory_match": decoded_match,
        "unpacked_inventory_match": dequant_match,
        "decoded_shape_match": shape_match,
        "metadata": metadata,
        "master_digest_before": before,
        "master_digest_after": after,
        "master_restored_exact": before == after,
        "note": ("Packed bytes are an artifact/weight payload, not resident "
                 "VRAM; no native INT4 kernel or memory reduction is claimed."),
    }


def build_model(config):
    t50.seed_all(config["training"]["seed"])
    model, family, _ = t50.build_model(config, "cpu")
    if family != "splot":
        raise RuntimeError("SPLOT model required")
    return model


def load_model(config, state):
    model = build_model(config)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def audit_arm(root, label, milestone, config_path, plan_path, expected,
              manifest_sha, preflight_digest):
    path = root / label / f"checkpoint-{milestone}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = load_json(config_path)
    plan = load_json(plan_path)
    identity = state.get("identity", {})
    config_sha = canonical_sha(config)
    plan_sha = common.sha256_file(plan_path)
    model = build_model(config)
    initial_digest = parameter_digest(model)
    model.load_state_dict(state["model"])
    model.eval()
    history = state.get("history", [])
    record = {
        "label": f"{label}-{milestone}",
        "path_label": f"{label}/checkpoint-{milestone}.pt",
        "bytes": path.stat().st_size,
        "sha256": common.sha256_file(path),
        "expected_sha256": expected,
        "hash_match": common.sha256_file(path) == expected,
        "identity": {
            "arm": identity.get("arm"),
            "manifest_sha256": identity.get("manifest_sha256"),
            "manifest_match": identity.get("manifest_sha256") == manifest_sha,
            "config_sha256": identity.get("config_sha256"),
            "config_match": identity.get("config_sha256") == config_sha,
            "plan_sha256": identity.get("plan_sha256"),
            "plan_match": identity.get("plan_sha256") == plan_sha,
            "plan_order_sha256": identity.get("plan_order_sha256"),
            "plan_order_match": identity.get("plan_order_sha256")
            == plan["order_sha256"],
            "seed": identity.get("seed"),
            "objective": identity.get("objective"),
            "test_blocks_read": identity.get("test_blocks_read"),
        },
        "step": state.get("step"),
        "content_tokens": state.get("content_tokens"),
        "history_count": state.get("history_count"),
        "history_length": len(history),
        "history_sha256": state.get("history_sha256"),
        "history_canonical_match": state.get("history_sha256")
        == common.sha256_bytes(common.canonical(history)),
        "order_sha256": state.get("order_sha256"),
        "order_match": state.get("order_sha256") == plan["order_sha256"],
        "model_parameters": sum(parameter.numel()
                                for parameter in model.parameters()),
        "model_parameter_tensors": len(list(model.parameters())),
        "model_digest": parameter_digest(model),
        "model_finite": all(bool(torch.isfinite(parameter).all())
                            for parameter in model.parameters()),
        "initial_digest": initial_digest,
        "initial_digest_expected": preflight_digest,
        "initial_digest_match": (initial_digest == preflight_digest
                                 if preflight_digest else None),
        "optimizer": optimizer_audit(state, model),
        "codec": codec_audit(model),
        "test_blocks_read": False,
    }
    return record


def audit_t0082(root, label, filename, config_path, expected, dataset_root,
                manifest_sha, panel_path):
    path = root / filename
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = load_json(config_path)
    identity = state.get("identity", {})
    model = load_model(config, state)
    record = {
        "label": label,
        "path_label": filename,
        "bytes": path.stat().st_size,
        "sha256": common.sha256_file(path),
        "expected_sha256": expected,
        "hash_match": common.sha256_file(path) == expected,
        "identity": {
            "mode_config_sha256": identity.get("config_sha256"),
            "config_match": identity.get("config_sha256") == canonical_sha(config),
            "manifest_sha256": identity.get("manifest_sha256"),
            "manifest_match": identity.get("manifest_sha256") == manifest_sha,
            "tokenizer_sha256": identity.get("tokenizer_sha256"),
            "objective": identity.get("objective"),
            "precision": identity.get("precision"),
            "backend": identity.get("backend"),
            "dispatch": identity.get("dispatch"),
            "weights_sha256": identity.get("weights_sha256"),
            "order_sha256": identity.get("order_sha256"),
        },
        "step": state.get("step"),
        "content_tokens": state.get("content_tokens"),
        "history_count": state.get("history_count"),
        "history_sha256": state.get("history_sha256"),
        "order_sha256": state.get("order_sha256"),
        "model_parameters": sum(parameter.numel()
                                for parameter in model.parameters()),
        "model_parameter_tensors": len(list(model.parameters())),
        "model_digest": parameter_digest(model),
        "model_finite": all(bool(torch.isfinite(parameter).all())
                            for parameter in model.parameters()),
        "optimizer": optimizer_audit(state, model),
        "codec": codec_audit(model),
        "test_blocks_read": False,
    }
    if panel_path is not None and Path(panel_path).exists():
        record["identity"]["panel_sha256"] = common.sha256_file(panel_path)
        record["identity"]["panel_match"] = (
            identity.get("panel_sha256") == common.sha256_file(panel_path))
    if dataset_root is not None:
        record["identity"]["dataset_manifest_matches"] = (
            identity.get("manifest_sha256") == manifest_sha)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms-root", required=True, type=Path)
    parser.add_argument("--plan-dir", required=True, type=Path)
    parser.add_argument("--attempt1-evidence", required=True, type=Path)
    parser.add_argument("--t0082-root", required=True, type=Path)
    parser.add_argument("--t0082-panel", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    attempt1 = args.attempt1_evidence
    arms_doc = load_json(attempt1 / "arms.json")
    checkpoints = load_json(attempt1 / "checkpoints.json")
    preflight = load_json(attempt1 / "preflight.json")
    preflight_digest = preflight["initial_identity"][0].split()[1]
    planned = arms_doc["arms"]
    expected_arm = {}
    for arm, data in planned.items():
        for item in data["checkpoint_inventory"]:
            expected_arm[(arm, item["name"])] = item["sha256"]
    expected_t82 = {
        item["name"].replace(" checkpoint", "").replace("T0082 I0 ", ""):
        item["sha256"] for item in checkpoints["artifacts"]
        if item["name"].startswith("T0082 I0")
    }
    plan_path = args.plan_dir / "plan-seed42.json"
    result = {
        "schema": "splot-t0089-checkpoint-identity-v1",
        "manifest_sha256": args.manifest_sha256,
        "preflight_initial_digest": preflight_digest,
        "arms": {},
        "t0082": {},
        "test_blocks_read": False,
    }
    for arm in ("P", "F", "L"):
        result["arms"][arm] = {}
        for milestone, key in (("12000000", "checkpoint-12000000.pt"),
                               ("24000000", "checkpoint-24000000.pt")):
            expected = expected_arm[(arm, key)]
            result["arms"][arm][milestone] = audit_arm(
                args.arms_root, arm, milestone,
                args.plan_dir / f"config-{arm}.json", plan_path,
                expected, args.manifest_sha256, preflight_digest)

    config_i0 = args.t0082_root / "preflight" / "config-I0.json"
    t82_manifest = load_json(args.t0082_root / "arms" / "I0" / "run.json")[
        "manifest_sha256"]
    for label, filename in (("6M", "checkpoint-6000000.pt"),
                            ("12M", "checkpoint-12000000.pt"),
                            ("24M", "checkpoint-final.pt")):
        expected = expected_t82[label]
        result["t0082"][label] = audit_t0082(
            args.t0082_root / "arms" / "I0", label, filename, config_i0,
            expected, None, t82_manifest, args.t0082_panel)
    result["all_arm_hashes_match"] = all(
        row["hash_match"] for arm in result["arms"].values()
        for row in arm.values())
    result["all_t0082_hashes_match"] = all(
        row["hash_match"] for row in result["t0082"].values())
    result["all_identity_match"] = all(
        row["identity"]["config_match"] and row["identity"]["plan_match"]
        and row["identity"]["plan_order_match"]
        and row["identity"]["manifest_match"]
        for arm in result["arms"].values() for row in arm.values())
    result["all_initial_digest_match"] = all(
        row["initial_digest_match"] for arm in result["arms"].values()
        for row in arm.values())
    result["all_codec_restore_exact"] = all(
        row["codec"]["master_restored_exact"]
        and row["codec"]["decoded_inventory_match"]
        for group in (result["arms"], result["t0082"])
        for row in (group.values() if group is result["t0082"]
                    else [item for arm in group.values()
                          for item in arm.values()]))
    common.write_json(args.out, result)
    print(json.dumps({
        "all_arm_hashes_match": result["all_arm_hashes_match"],
        "all_t0082_hashes_match": result["all_t0082_hashes_match"],
        "all_identity_match": result["all_identity_match"],
        "all_initial_digest_match": result["all_initial_digest_match"],
        "all_codec_restore_exact": result["all_codec_restore_exact"],
        "packed_bytes": {arm: {m: row["codec"]["packed_bytes"]
                                for m, row in group.items()}
                          for arm, group in result["arms"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
