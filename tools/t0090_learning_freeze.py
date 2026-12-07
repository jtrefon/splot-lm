"""Freeze the T0090/009 arm configs, prospective gates and capability probes.

Run before any real 100M outcome.  It writes deterministic configs and a study
record with runtime-local model identities; it never trains or reads sealed
data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0090_learning_common as common
import t0092_common as t92


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _config_with_memory(base):
    config = json.loads(json.dumps(base))
    config["memory"] = {
        "enabled": True,
        "d": base["dense"]["width"],
        "orders": [2, 3],
        "heads": 4,
        "rows": 4096,
        "row_dim": 32,
        "init_std": 0.02,
        "seed": common.SEED,
        "vocab_size": base["dense"]["vocab_size"],
        "special_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "bos_id": 1,
        "eos_id": 2,
        "allow_bos_sentinel": True,
        "strict_handles": False,
    }
    return config


def _config_with_control(base):
    config = json.loads(json.dumps(base))
    config["control"] = {"hidden1": 543, "hidden2": 1011}
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--instruction-commit", required=True)
    parser.add_argument("--t0092-study", required=True, type=Path)
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0092 = json.loads(args.t0092_study.read_text(encoding="utf-8"))
    base = json.loads((Path(args.t0092_study).parent / "config-S.json")
                      .read_text(encoding="utf-8"))
    configs = {
        "I0": base,
        "M0": _config_with_memory(base),
        "C0": _config_with_control(base),
    }
    paths = {}
    for arm, config in configs.items():
        path = out / f"config-{arm}.json"
        _write(path, config)
        paths[arm] = path
    # Runtime-local identity checks and shared-state equality.
    identity = {}
    reference_keys = None
    for arm in common.ARMS:
        config = dict(configs[arm])
        config["arm"] = arm
        model = common.build_model(config, arm, "cpu")
        if reference_keys is None:
            reference_keys = [key for key in model.state_dict()
                              if not key.startswith("memory.")
                              and not key.startswith("control.")]
        state = common.common_state(model, arm, reference_keys=reference_keys)
        inventory = common.arm_inventory(model, arm)
        identity[arm] = {
            "file": str(paths[arm].resolve().relative_to(Path.cwd().resolve())),
            "file_sha256": _hash(paths[arm]),
            "runtime_config_sha256": common.config_sha(config),
            "initial_model_digest": t92.parameter_digest(model),
            "initial_common_state_digest": state["digest"],
            "common_state_keys": state["keys"],
            "extra_state_keys": state["extras"],
            "inventory": inventory,
        }
        del model
    if not (identity["I0"]["initial_common_state_digest"]
            == identity["M0"]["initial_common_state_digest"]
            == identity["C0"]["initial_common_state_digest"]):
        raise SystemExit("common initialization is not exact")
    if identity["I0"]["inventory"]["parameters"] != 36_763_620:
        raise SystemExit("I0 parameter identity mismatch")
    if identity["M0"]["inventory"]["parameters"] != 37_911_269:
        raise SystemExit("M0 parameter identity mismatch")
    if identity["C0"]["inventory"]["parameters"] != 37_911_269:
        raise SystemExit("C0 parameter identity mismatch")
    if identity["M0"]["inventory"]["table_parameters"] != 1_048_576:
        raise SystemExit("M0 table identity mismatch")
    if identity["C0"]["inventory"]["control_parameters"] != 1_147_649:
        raise SystemExit("C0 control identity mismatch")
    expected_delta = 1_147_649
    if (identity["M0"]["inventory"]["parameters"]
            - identity["I0"]["inventory"]["parameters"] != expected_delta
            or identity["C0"]["inventory"]["parameters"]
            - identity["I0"]["inventory"]["parameters"] != expected_delta):
        raise SystemExit("allocation delta mismatch")

    stream = t92.schedule_lib.streamlib.IndependentStream.open(
        args.stream, common.MANIFEST)
    schedule = common.make_schedule(stream, args.plan)
    summary = schedule.summary()
    plan_summary = json.loads(args.plan.read_text())["summary"]
    cursors = {
        "cursor_0": schedule.cursor_state(0),
        "cursor_25m": schedule.cursor_state(
            _index_at(schedule, 25_000_000)),
        "cursor_50m": schedule.cursor_state(
            _index_at(schedule, 50_000_000)),
        "cursor_100m": schedule.cursor_state(
            len(json.loads(args.plan.read_text())["blocks"])),
    }
    # Prefer exact milestone cursors from the frozen plan prefixes.
    for target, key in ((25_000_000, "cursor_25m"),
                        (50_000_000, "cursor_50m")):
        cursors[key] = schedule.cursor_state(_index_at(schedule, target))

    tokenizer = production_tokenizer(args.tokenizer)
    cases, cases_sha = common.capability_cases(tokenizer)
    if cases_sha != "4eab30bb6d5a17edb7d54b15d21079e46d6bdf102b44653345df087caab58758":
        raise SystemExit("frozen capability case identity mismatch")

    study = {
        "schema": "splot-t0090-learning-study-v1",
        "task": "T0090",
        "attempt": "009",
        "status": "frozen_authorized",
        "instruction_commit": args.instruction_commit,
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "mask_sha256": common.MASK,
        "arms": identity,
        "shared": {
            "seed": common.SEED,
            "fresh_initialization": True,
            "common_state_exact": True,
            "batch_blocks": common.BATCH_BLOCKS,
            "accum_steps": common.ACCUM_STEPS,
            "effective_blocks_per_update": 32,
            "sequence_length": common.SEQUENCE_LENGTH,
            "precision": "fp32",
            "objective": "native A2 loops2",
            "optimizer": "native Muon/AdamW lr 0.003",
            "global_gradient_clip": common.CLIP,
            "same_ordered_schedule": True,
            "same_unique_targets": True,
            "prior_s_is_external_sanity_comparator_only": True,
            "i0_is_fresh_not_a_reuse_of_t0092_s": True,
        },
        "schedule": {
            "blocks": plan_summary["blocks"],
            "segments": plan_summary["segments"],
            "updates": 6252,
            "content_tokens": plan_summary["content_tokens"],
            "content_bytes": plan_summary["content_bytes"],
            "ntp_labels": 100_008_817,
            "a2_labels": 99_808_664,
            "cursors": cursors,
        },
        "data_rights": t0092["data_rights"],
        "gates": {
            "original_m0_preregistration": {
                "m0_vs_i0_25m_minimum_improvement_bpb": 0.01,
                "m0_vs_i0_50m_minimum_improvement_bpb": 0.01,
                "m0_vs_i0_100m_noninferiority_margin_bpb": 0.005,
                "allocation_control_must_not_explain_entire_gain": True,
                "allocation_control_rule": (
                    "At 100M, M0 content BPB must be strictly lower than C0 "
                    "as well as noninferior to I0."),
                "no_early_quality_stop": True,
            },
            "late_benefit_supplement": {
                "m0_vs_i0_100m_minimum_improvement_bpb": 0.01,
                "m0_vs_c0_100m_minimum_improvement_bpb": 0.01,
                "paired_group_interval_upper_must_be_below_zero": True,
                "fixed_seed_exploratory": True,
                "no_population_inference": True,
            },
        },
        "capability": {
            "cases_sha256": cases_sha,
            "case_count": len(cases),
            "dev_cases": sum(1 for case in cases
                             if case["split"] == "dev"),
            "held_cases": sum(1 for case in cases
                              if case["split"] == "held"),
            "tokenizer": "production BPE16k",
            "dev_held_frozen": True,
            "retrieval_tasks": ["retrieval", "copy_vs_retrieval",
                                "context_distance"],
            "max_dev_case_loss_vs_i0": 1,
            "no_new_failure_class_rule": (
                "No (task, language) cell may go from at least one correct "
                "case under I0 to zero correct cases under M0, and no task "
                "cell may lose every correct case."),
            "long_probe": {
                "name": common.long_document_probe_name(),
                "min_document_tokens": common.LONG_PROBE_MIN_DOCUMENT_TOKENS,
                "maximum_m0_regression_bpb": 0.02,
            },
            "per_language_domain": (
                "Report full-validation content BPB by language and domain "
                "for I0, M0 and C0; descriptive, no post-outcome gate change."),
            "paired_group_bootstrap": {
                "comparisons": ["M0_minus_I0", "M0_minus_C0", "C0_minus_I0"],
                "resamples": 10000,
                "seed": 42,
                "conditional_on_fixed_validation_groups": True,
                "population_inference": False,
            },
            "no_sealed_test": True,
            "no_capability_claim": True,
        },
        "evaluation": {
            "milestones": [0, 25_000_000, 50_000_000, 100_000_000],
            "full_development_validation": True,
            "eos_separate": True,
            "offset2_target_bytes_required": True,
            "route_count_oracle_required": True,
            "fp64_oracle": True,
            "groups_returned": True,
        },
        "launch": {
            "requires_zero_open_prs": True,
            "requires_local_owner_launch": True,
            "no_merge_no_auto_next": True,
            "workload_supervisor": "t0092_supervisor.py",
            "allocator_fraction": 0.5,
            "host_memory_guard_gb": 12,
        },
        "test_blocks_read": False,
        "training_performed": False,
    }
    common.write(out / "study.json", study)
    print(json.dumps({
        "arms": {arm: {"parameters": identity[arm]["inventory"]["parameters"],
                       "config_sha": identity[arm]["runtime_config_sha256"]}
                 for arm in common.ARMS},
        "common_state_exact": True,
        "capability_cases_sha256": cases_sha,
        "schedule": study["schedule"],
    }, indent=2))
    return 0


def _index_at(schedule, target):
    # Prefix arrays are monotone; find the first block index reaching target.
    values = schedule.prefix_content
    low, high = 0, len(values) - 1
    while low < high:
        mid = (low + high) // 2
        if values[mid] < target:
            low = mid + 1
        else:
            high = mid
    return low


def production_tokenizer(path):
    import t0086_production_adapter as production
    return production.ProductionTokenizer(path)


if __name__ == "__main__":
    raise SystemExit(main())
