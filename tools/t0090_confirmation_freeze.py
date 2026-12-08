"""Freeze the T0090/011 three-seed confirmation configs and analysis manifest.

Run before any real confirmation outcome.  The tool writes one config set per
fresh seed (43/44/45), verifies exact per-seed common initialization across
I0/M0/C0, proves the unchanged seed42 semantics against the frozen /009
identities, and writes per-seed studies plus one master analysis manifest.
It never trains, reads sealed data or overwrites /009 configs/evidence.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0090_learning_common as common
import t0092_common as t92

SEEDS = (43, 44, 45)
ARM_ORDER = {
    43: ("I0", "M0", "C0"),
    44: ("M0", "C0", "I0"),
    45: ("C0", "I0", "M0"),
}
EXPECTED = {
    "I0": 36_763_620,
    "M0": 37_911_269,
    "C0": 37_911_269,
}
TABLE_PARAMETERS = 1_048_576
CONTROL_PARAMETERS = 1_147_649
ALLOCATION_DELTA = 1_147_649
FROZEN_CASES_SHA = (
    "4eab30bb6d5a17edb7d54b15d21079e46d6bdf102b44653345df087caab58758")
FROZEN_SEED42_COMMON = (
    "72289e88481b24f8a82800137f29e0d8bb99dbd3dc16e34aa6f36dbe72afbed2")
FROZEN_SEED42_MODELS = {
    "I0": "72289e88481b24f8a82800137f29e0d8bb99dbd3dc16e34aa6f36dbe72afbed2",
    "M0": "fbe2009efbb10bc4b045b59c70f384040e300aa36c0c276abcc9084eeeba52f3",
    "C0": "72a2ab79484c4c8386dc0f47f8d8cb7221994f98dcb489999977895f69258b3b",
}
T975_DF2 = 4.302652729911275


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _index_at(schedule, target):
    values = schedule.prefix_content
    low, high = 0, len(values) - 1
    while low < high:
        mid = (low + high) // 2
        if values[mid] < target:
            low = mid + 1
        else:
            high = mid
    return low


def _config_with_memory(base, seed):
    config = copy.deepcopy(base)
    config["memory"] = {
        "enabled": True,
        "d": base["dense"]["width"],
        "orders": [2, 3],
        "heads": 4,
        "rows": 4096,
        "row_dim": 32,
        "init_std": 0.02,
        "seed": seed,
        "vocab_size": base["dense"]["vocab_size"],
        "special_ids": [0, 1, 2, 3, 4, 5, 6, 7],
        "bos_id": 1,
        "eos_id": 2,
        "allow_bos_sentinel": True,
        "strict_handles": False,
    }
    return config


def _config_with_control(base):
    config = copy.deepcopy(base)
    config["control"] = {"hidden1": 543, "hidden2": 1011}
    return config


def _production_tokenizer(path):
    import t0086_production_adapter as production
    return production.ProductionTokenizer(path)


def _changed_paths(left, right, prefix=""):
    """Return dotted paths whose values differ between two configs."""
    if isinstance(left, dict) and isinstance(right, dict):
        changed = []
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                changed.append(path)
            else:
                changed.extend(_changed_paths(left[key], right[key], path))
        return changed
    if isinstance(left, list) and isinstance(right, list):
        if left == right:
            return []
        return [prefix]
    return [] if left == right else [prefix]


def _seed_identity(seed, configs, study_paths):
    identity = {}
    reference_keys = None
    digests = {}
    for arm in common.ARMS:
        config = copy.deepcopy(configs[arm])
        config["arm"] = arm
        model = common.build_model(config, arm, "cpu")
        if reference_keys is None:
            reference_keys = [
                key for key in model.state_dict()
                if not key.startswith("memory.")
                and not key.startswith("control.")]
        state = common.common_state(model, arm,
                                    reference_keys=reference_keys)
        digests[arm] = state["digest"]
        identity[arm] = {
            "file": str(study_paths[arm].resolve().relative_to(
                Path.cwd().resolve())),
            "file_sha256": _hash(study_paths[arm]),
            "runtime_config_sha256": common.config_sha(config),
            "initial_model_digest": t92.parameter_digest(model),
            "initial_common_state_digest": state["digest"],
            "common_state_keys": state["keys"],
            "extra_state_keys": state["extras"],
            "inventory": common.arm_inventory(model, arm),
        }
        del model
    if len(set(digests.values())) != 1:
        raise SystemExit(f"seed {seed} common initialization is not exact")
    if not (identity["I0"]["inventory"]["parameters"] == EXPECTED["I0"]
            and identity["M0"]["inventory"]["parameters"] == EXPECTED["M0"]
            and identity["C0"]["inventory"]["parameters"] == EXPECTED["C0"]):
        raise SystemExit(f"seed {seed} parameter identity mismatch")
    if identity["M0"]["inventory"]["table_parameters"] != TABLE_PARAMETERS:
        raise SystemExit(f"seed {seed} M0 table identity mismatch")
    if identity["C0"]["inventory"]["control_parameters"] != CONTROL_PARAMETERS:
        raise SystemExit(f"seed {seed} C0 control identity mismatch")
    if (identity["M0"]["inventory"]["parameters"]
            - identity["I0"]["inventory"]["parameters"] != ALLOCATION_DELTA
            or identity["C0"]["inventory"]["parameters"]
            - identity["I0"]["inventory"]["parameters"] != ALLOCATION_DELTA):
        raise SystemExit(f"seed {seed} allocation delta mismatch")
    return identity, digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--base-configs", required=True, type=Path)
    parser.add_argument("--base-study", required=True, type=Path)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--instruction-commit", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--t0092-study", required=True, type=Path)
    parser.add_argument("--seeds", default="43,44,45")
    args = parser.parse_args()

    seeds = tuple(int(value) for value in args.seeds.split(","))
    if seeds != SEEDS:
        raise SystemExit("confirmation seeds must be exactly 43,44,45")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit("confirmation config directory must be empty")

    base_study = common.load(args.base_study)
    if base_study.get("attempt") != "009":
        raise SystemExit("base study is not the frozen /009 study")
    base_configs = {}
    for arm in common.ARMS:
        path = args.base_configs / f"config-{arm}.json"
        if _hash(path) != base_study["arms"][arm]["file_sha256"]:
            raise SystemExit(f"base /009 config changed: {arm}")
        base_configs[arm] = common.load(path)
    # Seed42 rebuild proves the shared seed plumbing did not change /009.
    frozen42 = {}
    reference_keys = None
    for arm in common.ARMS:
        config = copy.deepcopy(base_configs[arm])
        config["arm"] = arm
        model = common.build_model(config, arm, "cpu")
        if reference_keys is None:
            reference_keys = [
                key for key in model.state_dict()
                if not key.startswith("memory.")
                and not key.startswith("control.")]
        state = common.common_state(model, arm,
                                    reference_keys=reference_keys)
        frozen42[arm] = {
            "common": state["digest"],
            "model": t92.parameter_digest(model),
        }
        del model
    if any(value["common"] != FROZEN_SEED42_COMMON
           for value in frozen42.values()):
        raise SystemExit("seed42 common state changed")
    if any(frozen42[arm]["model"] != FROZEN_SEED42_MODELS[arm]
           for arm in common.ARMS):
        raise SystemExit("seed42 model identity changed")

    t0092 = common.load(args.t0092_study)
    stream = t92.schedule_lib.streamlib.IndependentStream.open(
        args.stream, common.MANIFEST)
    schedule = common.make_schedule(stream, args.plan)
    # summary() builds the compact prefix arrays once and returns the exact
    # frozen milestone cursors; do not query prefix_content before this call.
    schedule_summary = schedule.summary()
    plan_doc = common.load(args.plan)
    plan_summary = plan_doc["summary"]
    expected_plan = {
        "blocks": 200_043,
        "segments": 200_153,
        "content_tokens": 100_000_000,
        "content_bytes": 325_594_960,
        "updates": 6_252,
        "ntp_labels": 100_008_817,
        "a2_labels": 99_808_664,
    }
    for key, value in expected_plan.items():
        actual = (plan_summary.get(key) if key in plan_summary
                  else schedule_summary.get(key))
        if actual != value:
            raise SystemExit(f"frozen plan mismatch: {key}")
    cursors = {
        "cursor_0": schedule_summary["cursor_0"],
        "cursor_25m": schedule_summary["cursor_25m"],
        "cursor_50m": schedule_summary["cursor_50m"],
        "cursor_100m": schedule_summary["cursor_100m"],
    }
    tokenizer = _production_tokenizer(args.tokenizer)
    cases, cases_sha = common.capability_cases(tokenizer)
    if cases_sha != FROZEN_CASES_SHA:
        raise SystemExit("frozen capability case identity mismatch")

    per_seed = {}
    all_seed_digests = {}
    for seed in seeds:
        configs = {
            "I0": copy.deepcopy(base_configs["I0"]),
            "M0": _config_with_memory(base_configs["M0"], seed),
            "C0": _config_with_control(base_configs["C0"]),
        }
        for arm in common.ARMS:
            configs[arm]["training"]["seed"] = seed
            changed = set(_changed_paths(base_configs[arm], configs[arm]))
            expected_changes = {"training.seed"}
            if arm == "M0":
                expected_changes.add("memory.seed")
            if changed != expected_changes:
                raise SystemExit(
                    f"seed {seed} {arm} changed unexpected config paths: "
                    f"{sorted(changed)}")
            path = out / f"seed-{seed}" / f"config-{arm}.json"
            _write(path, configs[arm])
        study_paths = {
            arm: out / f"seed-{seed}" / f"config-{arm}.json"
            for arm in common.ARMS}
        identity, digests = _seed_identity(seed, configs, study_paths)
        all_seed_digests[seed] = digests
        seed_study = {
            "schema": "splot-t0090-confirmation-seed-study-v1",
            "task": "T0090",
            "attempt": "011",
            "seed": seed,
            "status": "frozen_authorized",
            "instruction_commit": args.instruction_commit,
            "freeze_source_commit": args.source_commit,
            "manifest_sha256": common.MANIFEST,
            "plan_sha256": common.PLAN,
            "ordered_block_sha256": common.ORDERED,
            "tokenizer_sha256": common.TOKENIZER,
            "mask_sha256": common.MASK,
            "arms": identity,
            "shared": {
                "seed": seed,
                "seed42_excluded_from_primary_confirmation": True,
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
                "no_prior_arm_reuse": True,
                "no_sealed_read": True,
                "arm_order": list(ARM_ORDER[seed]),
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
                        "At 100M, M0 content BPB must be strictly lower than "
                        "C0 as well as noninferior to I0."),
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
                    "No (task, language) cell may go from at least one "
                    "correct case under I0 to zero correct cases under M0, "
                    "and no task cell may lose every correct case."),
                "long_probe": {
                    "name": common.long_document_probe_name(),
                    "min_document_tokens":
                        common.LONG_PROBE_MIN_DOCUMENT_TOKENS,
                    "maximum_m0_regression_bpb": 0.02,
                },
                "all_milestones": ["025M", "050M", "100M"],
                "guard_at_all_milestones": True,
                "final_only_comparability": True,
                "diagnostic_readouts": ["content_only", "eos_only",
                                        "candidate_length"],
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
                "workload_supervisor": "t0090_learning_supervisor.py",
                "allocator_fraction": 0.5,
                "host_memory_guard_gb": 12,
            },
            "test_blocks_read": False,
            "training_performed": False,
        }
        seed_study_path = out / f"seed-{seed}" / "study.json"
        _write(seed_study_path, seed_study)
        per_seed[str(seed)] = {
            "study": str(seed_study_path.resolve().relative_to(
                Path.cwd().resolve())),
            "study_sha256": _hash(seed_study_path),
            "arm_order": list(ARM_ORDER[seed]),
            "arms": identity,
        }

    if len({tuple(sorted(digests.values()))
            for digests in all_seed_digests.values()}) != len(seeds):
        raise SystemExit("seed-specific initial states are not distinct")
    if any(digests[arm] == FROZEN_SEED42_COMMON
           for digests in all_seed_digests.values() for arm in common.ARMS):
        raise SystemExit("confirmation seed reused the seed42 state")

    master = {
        "schema": "splot-t0090-confirmation-study-v1",
        "task": "T0090",
        "attempt": "011",
        "status": "frozen_authorized",
        "instruction_commit": args.instruction_commit,
        "freeze_source_commit": args.source_commit,
        "seeds": list(seeds),
        "seed42_excluded_from_primary_confirmation": True,
        "arm_order": {str(seed): list(ARM_ORDER[seed]) for seed in seeds},
        "per_seed": per_seed,
        "manifest_sha256": common.MANIFEST,
        "plan_sha256": common.PLAN,
        "ordered_block_sha256": common.ORDERED,
        "tokenizer_sha256": common.TOKENIZER,
        "mask_sha256": common.MASK,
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
                "no_early_quality_stop": True,
            },
            "late_benefit_supplement": {
                "m0_vs_i0_100m_minimum_improvement_bpb": 0.01,
                "m0_vs_c0_100m_minimum_improvement_bpb": 0.01,
                "paired_group_interval_upper_must_be_below_zero": True,
                "fixed_seed_exploratory": True,
                "no_population_inference": True,
            },
            "confirmation": {
                "primary_contrasts": ["M0_minus_I0", "M0_minus_C0"],
                "milestone": "100M",
                "mean_seed_contrast_maximum_bpb": -0.01,
                "mean_rule": "mean <= -0.01 for EACH primary contrast",
                "one_sided_bonferroni_alpha": 0.025,
                "student_t_df": 2,
                "student_t_one_sided_975_quantile": T975_DF2,
                "upper_bound_rule": (
                    "one-sided 97.5% Student-t upper bound below zero for "
                    "BOTH primary contrasts"),
                "normality_assumption_exploratory": True,
                "no_group_pooling_as_independent_seeds": True,
                "exact_sign_pattern_sensitivity": True,
                "no_early_quality_stop": True,
            },
        },
        "analysis": {
            "frozen_before_outcome": True,
            "primary_contrasts": ["M0_minus_I0", "M0_minus_C0"],
            "validation_groups": 2057,
            "paired_group_resamples": 10000,
            "bootstrap_seed_rule": (
                "4300 + seed for M0_minus_I0; 5300 + seed for M0_minus_C0"),
            "conditional_on_fixed_validation_groups": True,
            "seed_level_inference": True,
            "student_t_df": 2,
            "student_t_two_sided_95_quantile": T975_DF2,
            "student_t_one_sided_975_quantile": T975_DF2,
            "normality_caveat": (
                "Three seed contrasts are exploratory and underpowered; the "
                "normal approximation is an assumption, not a population "
                "claim."),
            "sign_test": "exact two-sided sign test, n=3, underpowered",
            "individual_seed_reporting_required": True,
            "original_gate_per_seed": True,
            "late_gate_per_seed": True,
            "no_cherry_picking": True,
            "no_reseeding": True,
            "no_substitution": True,
        },
        "capability": {
            "cases_sha256": cases_sha,
            "case_count": len(cases),
            "dev_cases": sum(1 for case in cases
                             if case["split"] == "dev"),
            "held_cases": sum(1 for case in cases
                              if case["split"] == "held"),
            "all_milestones": ["025M", "050M", "100M"],
            "guard_at_all_milestones": True,
            "final_only_comparability": True,
            "max_dev_case_loss_vs_i0": 1,
            "no_new_failure_class_rule": (
                "No (task, language) cell may go from at least one correct "
                "case under I0 to zero correct cases under M0, and no task "
                "cell may lose every correct case."),
            "long_probe": {
                "name": common.long_document_probe_name(),
                "min_document_tokens":
                    common.LONG_PROBE_MIN_DOCUMENT_TOKENS,
                "maximum_m0_regression_bpb": 0.02,
            },
            "diagnostic_readouts": ["content_only", "eos_only",
                                    "candidate_length"],
            "per_language_domain": True,
            "no_sealed_test": True,
            "no_capability_claim": True,
        },
        "preservation": {
            "t0090_009_study_sha256": _hash(args.base_study),
            "t0090_009_configs_sha256": {
                arm: _hash(args.base_configs / f"config-{arm}.json")
                for arm in common.ARMS},
            "t0090_009_attempt_result_sha256": _hash(
                Path("experiments/results/T0090/attempt-009/result.json")),
            "t0090_m0_preregistration_sha256": _hash(
                Path("research/evaluation/t0090-m0-preregistration.md")),
            "t0090_m0_late_supplement_sha256": _hash(
                Path("research/evaluation/t0090-m0-late-benefit-supplement.md")),
            "expected_unchanged": True,
        },
        "launch": {
            "requires_zero_open_prs": True,
            "requires_local_owner_launch": True,
            "no_merge_no_auto_next": True,
            "workload_supervisor": "t0090_learning_supervisor.py",
            "allocator_fraction": 0.5,
            "host_memory_guard_gb": 12,
        },
        "test_blocks_read": False,
        "training_performed": False,
    }
    master_path = out / "study.json"
    _write(master_path, master)
    print(json.dumps({
        "seeds": list(seeds),
        "arm_order": master["arm_order"],
        "per_seed": {
            seed: {
                "common": all_seed_digests[seed]["I0"],
                "study_sha256": per_seed[str(seed)]["study_sha256"],
            } for seed in seeds},
        "seed42_unchanged": True,
        "capability_cases_sha256": cases_sha,
        "master_sha256": _hash(master_path),
        "schedule": master["schedule"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
