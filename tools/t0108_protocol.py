#!/usr/bin/env python3
"""T0108/001 frozen protocol, panel contract and report schema definitions.

This is executable preparation for a later separately authorized Linux
evaluation.  No real checkpoint is discovered, fabricated or loaded here.
The proposed T0095 trajectory checkpoints are declarations only until a Linux
owner supplies explicit verified manifests.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "rep"))

PROTOCOL_SCHEMA = "splot-T0108-protocol-v1"
PANEL_SCHEMA = "splot-T0108-panel-v1"
REPORT_SCHEMA = "splot-T0108-report-v1"
COST_SCHEMA = "splot-T0108-cost-plan-v1"
CHECKPOINT_MANIFEST_SCHEMA = "splot-T0108-checkpoint-manifest-v1"
TASK = "T0108"
ATTEMPT = 1
PROPOSED_MILESTONES = (
    ("0", 0),
    ("100M", 100_000_000),
    ("250M", 250_000_000),
    ("500M", 500_000_000),
    ("1B", 1_000_000_000),
    ("1.5B", 1_500_000_000),
    ("2B", 2_000_000_000),
)
MANDATORY_CONTEXTS = (128, 512)
OPTIONAL_CONTEXTS = (1024,)
GENERATED_BUDGET = 32
EOS_TOKEN_ID = 2
PLANNED_FAMILIES_PER_LANGUAGE_CONTEXT = 16
TIMING_REPEATS = 5
CORRECTNESS_REPEATS = 1
PANEL_SEED = 20261215
PROPOSED_T0095_PARAMETERS = 36_763_620
PANEL_SELECTION_METHOD = (
    "deterministic_sha256_rank_within_language_and_domain_over_explicit_"
    "authorized_dev_and_held_splits_only_never_sealed_or_test"
)
ALLOWED_SPLITS = ("dev", "held_authorized")
VARIANTS = (
    {"name": "d0_target_only", "role": "reference",
     "available": True,
     "description": "optimized full-depth target-only R2 greedy D0 output/cost reference"},
    {"name": "d1_shallow_if_supported", "role": "optional_arm",
     "available": False,
     "reason": "No qualified T0108 D1 shallow adapter is frozen; explicitly unavailable, not substituted"},
    {"name": "d2_ordinary_joint", "role": "speculative_arm",
     "available": True,
     "description": "ordinary joint R2 D2 with shallow R1 draft head, labels exact"},
    {"name": "d2_anchored_full_depth", "role": "speculative_arm",
     "available": True,
     "description": "anchored full-depth R2 D2, first draft R2 argmax, second native offset-2 R2"},
    {"name": "t0105_partition_stable", "role": "speculative_arm",
     "available": True,
     "description": "T0105 sequential partition-stable two-token candidate with immutable snapshot"},
)
HISTORIC_PRACTICAL_GATE = {
    "median_paired_decode_reduction_min": 0.10,
    "median_paired_decode_reduction_contexts": [128, 512],
    "worst_cell_paired_decode_reduction_min": -0.05,
    "material_e2e_regression": {
        "definition": "median paired end-to-end wall reduction < 0.0 "
                      "(any median e2e regression blocks the gate)",
        "min_median_e2e_reduction": 0.0,
    },
    "correctness_prerequisite": (
        "all matched paired cells, routes, rollback/alias, replay roles, "
        "A2/NTP structure and D0038 independently calibrated envelope pass; "
        "any cell failure blocks the gate and no timing claim is made"),
    "scope": "later Linux hardware measurement only; this Mac task makes no benchmark decision",
}


def utc(epoch=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",
                         time.gmtime(time.time() if epoch is None else epoch))


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                   allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json_strict(path):
    def reject(value):
        raise ValueError("nonfinite_json_constant:" + str(value))

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate_json_key:" + str(key))
            result[key] = value
        return result

    return json.loads(Path(path).read_text(encoding="utf-8"),
                      parse_constant=reject, object_pairs_hook=unique)


def protocol_payload():
    """Frozen prospective protocol payload; no real manifest hashes invented."""
    variants = [dict(item) for item in VARIANTS]
    planned_variant_names = [item["name"] for item in variants]
    available_variant_names = [item["name"] for item in variants
                               if item["available"]]
    return {
        "schema": PROTOCOL_SCHEMA,
        "task": TASK,
        "attempt": ATTEMPT,
        "frozen_before_outcomes": True,
        "scope": (
            "Mac-only executable preparation using CPU/mock/tiny synthetic "
            "weights; no real checkpoint load, accelerator, training, Linux "
            "intervention, transfer or architecture decision"),
        "resource_question": (
            "Does maturity improve offset-2 prediction and realized exact "
            "greedy speculative utility sufficiently to justify native MTP "
            "on trained SPLOT? A single trajectory is not a matched A2-vs-NTP "
            "training ablation and cannot establish net benefit of training "
            "the A2 head."),
        "t0095_reference": {
            "trajectory": "single Nano R2 native A2 I0 linear trajectory",
            "parameter_count": PROPOSED_T0095_PARAMETERS,
            "exposure_unit": "committed content targets (not unique tokens, not parameters)",
            "milestone_checkpoints": [
                {"label": label, "milestone_exposures": exposures,
                 "manifest_admitted": False, "manifest_sha256": None,
                 "actual_content_targets": None, "unique_content_tokens": None,
                 "note": "proposed declaration only; Linux owner must supply explicit verified manifest"}
                for label, exposures in PROPOSED_MILESTONES],
            "exposures_not_unique_tokens": True,
            "parameters_not_targets": True,
            "trajectory_not_training_ablation": True,
        },
        "checkpoint_contract": {
            "schema": CHECKPOINT_MANIFEST_SCHEMA,
            "no_hardcoded_paths": True,
            "no_filesystem_discovery": True,
            "missing_identity_fails_closed": True,
            "required_identity_fields": [
                "checkpoint file sha256/bytes", "config file sha256 and canonical config sha256",
                "tokenizer file sha256/format/vocab", "panel file sha256 and canonical panel sha256",
                "source training commit and protocol/workbench source digest",
                "milestone_label and milestone_exposures",
                "actual_content_targets and unique_content_tokens",
                "R2/A2 identity and objective metadata", "rights registry sha256 and identity",
                "admission manifest path/sha256 reusing T0096 strict admission"],
            "admission_reuse": "tools/t0096_checkpoint.py admit(allow_fixture, load_weights)",
            "real_manifests_only_from_later_linux_owner": True,
        },
        "panel_contract": {
            "schema": PANEL_SCHEMA,
            "panel_seed": PANEL_SEED,
            "selection_method": PANEL_SELECTION_METHOD,
            "allowed_splits": list(ALLOWED_SPLITS),
            "sealed_or_test_splits_forbidden": True,
            "mandatory_contexts": list(MANDATORY_CONTEXTS),
            "optional_contexts": list(OPTIONAL_CONTEXTS),
            "optional_context_requires_later_admission": True,
            "planned_families_per_language_per_context": PLANNED_FAMILIES_PER_LANGUAGE_CONTEXT,
            "languages": ["en", "pl"],
            "prompt_identity": "exact prompt token ids and SHA-256 per family/context",
            "counterfactual_identity": (
                "explicit same-length swap and absent-needle prompts with "
                "SHA-256; same prompt before divergence; matched target "
                "lengths; chance baseline; never an all-one claim"),
            "never_consume_sealed": True,
            "no_outcome_selection": True,
        },
        "evaluation": {
            "variants": variants,
            "planned_variant_names": planned_variant_names,
            "available_variant_names": available_variant_names,
            "mandatory_contexts": list(MANDATORY_CONTEXTS),
            "optional_contexts": list(OPTIONAL_CONTEXTS),
            "optional_context_admitted": False,
            "generated_budget": GENERATED_BUDGET,
            "eos_token_id": EOS_TOKEN_ID,
            "eos_policy": (
                "stop after committing EOS; report EOS-truncated cells with "
                "committed and planned counts; never drop or zero-fill cells"),
            "fixed_denominator": {
                "planned_tokens_per_cell": GENERATED_BUDGET,
                "correctness_repeats": CORRECTNESS_REPEATS,
                "timing_repeats": TIMING_REPEATS,
                "row_key": ["checkpoint_id", "family_id", "context", "variant", "repeat"],
                "missing_policy": "explicit missing/blocked row; never silently omitted or zero-filled",
            },
            "draft_source": "previous committed state only; never true continuation or held gold tokens",
            "greedy_vs_intrinsic_separation": (
                "greedy acceptance, intrinsic offset-2 accuracy and teacher-"
                "forced NTP/A2 metrics are reported separately"),
            "variants_unavailable_explicit": ["d1_shallow_if_supported"],
        },
        "sample_size": {
            "families_per_language_per_context": PLANNED_FAMILIES_PER_LANGUAGE_CONTEXT,
            "languages": ["en", "pl"],
            "contexts": [128, 512],
            "correctness_repeats": CORRECTNESS_REPEATS,
            "timing_repeats": TIMING_REPEATS,
            "frozen_prospectively": True,
            "power_limit": (
                "No mature T0095 A2 acceptance/cost endpoint replication "
                "variance is available locally on Mac; power is not claimed. "
                "The 16-family/language/context support is a predeclared "
                "descriptive minimum with family-cluster paired bootstrap CIs "
                "and explicit power limits; no tuning on held outcomes."),
            "fixture_profile_note": (
                "CPU/mock fixture evidence uses a separately labelled small "
                "fixture profile (2 families, 2 synthetic checkpoints, "
                "repeat 1) to exercise schema/oracles; it is not a real "
                "sample-size or learned result."),
        },
        "practical_gate": copy.deepcopy(HISTORIC_PRACTICAL_GATE),
        "paired_reporting_rules": {
            "bootstrap_unit": "family cluster paired by checkpoint",
            "bootstrap_seed": 20261215,
            "bootstrap_draws": 2000,
            "ci": "95% percentile bootstrap",
            "context_summary": "per-context medians and worst cell plus all counts",
            "no_pooling_away_failure": True,
            "missing_baseline_or_cell_fails_closed": True,
            "descriptive_maturity_differences_only": (
                "paired changes across checkpoints are descriptive, not "
                "independent samples and not causal proof of A2 training benefit"),
        },
        "cost_plan": {
            "schema": COST_SCHEMA,
            "correctness_qualification_separate_from_timing": True,
            "timing_order": "uninstrumented synchronized warmup then alternating arm order",
            "matching": ["source_commit", "precision", "device", "dispatch", "prompt", "budget"],
            "required_measurements": [
                "warmup flag", "prefill_s", "decode_s", "total_wall_s",
                "latency_per_committed_token_s", "throughput_committed_tokens_per_s",
                "peak_device_memory_bytes", "peak_host_memory_bytes",
                "actual_target_forward_calls", "actual_shallow_forward_calls",
                "actual_readout_positions", "actual_route_positions"],
            "forecast": {
                "includes": ["correctness cells", "timing warmups", "timing repeats",
                             "all available arms", "all admitted checkpoints"],
                "admission_required_before_real_run": True,
                "no_launch_authorization_on_mac": True,
            },
            "no_benchmark_or_architecture_decision_on_mac": True,
        },
        "a2_training_overhead_note": {
            "separate_future_design": (
                "Future separate reviewed task: matched A0 (NTP-only) vs A2 "
                "(native offset-2 objective) training arms with identical "
                "initialization, data order, parameter count, compute/token "
                "budget, optimizer and evaluation; measure training wall, "
                "memory and endpoint NTP/MTP quality to establish net "
                "benefit. Current single T0095 trajectory cannot identify "
                "A2-training overhead or causal benefit."),
            "training_authorized_here": False,
        },
        "linux_execution_checklist": [
            "after T0095 handover review and separately merged reviewed spec",
            "named owner authorization and fresh live host/device admission",
            "explicit verified checkpoint manifests for all proposed milestones; no discovery",
            "freeze authorized dev/held panel before outcomes; never consume sealed splits",
            "verify tokenizer/config/checkpoint/source/rights/panel digests and tiny preflight shapes",
            "separate correctness qualification from uninstrumented timing; fail closed on any cell",
            "synchronized warmup alternating matched arms; record all timing/memory/compute fields",
            "all-arm prospective resource forecast and reserve before allocation",
            "preserve native MTP; no architecture adoption/rejection from descriptive trajectory",
        ],
        "no_real_checkpoint_loaded": True,
        "no_learned_or_benchmark_claim": True,
    }


def protocol_digest(payload=None):
    payload = protocol_payload() if payload is None else payload
    clean = dict(payload)
    clean.pop("protocol_sha256", None)
    return digest(clean)


def frozen_protocol():
    payload = protocol_payload()
    payload["protocol_sha256"] = protocol_digest(payload)
    return payload


def validate_protocol(value):
    errors = []
    payload = protocol_payload()
    if not isinstance(value, dict):
        return {"pass": False, "errors": ["protocol_not_object"]}
    expected_digest = protocol_digest(payload)
    if value.get("schema") != PROTOCOL_SCHEMA:
        errors.append("protocol_schema_mismatch")
    if value.get("protocol_sha256") != expected_digest:
        errors.append("protocol_digest_mismatch")
    for key in ("frozen_before_outcomes", "practical_gate", "cost_plan",
                "panel_contract", "evaluation", "checkpoint_contract"):
        if key not in value:
            errors.append("missing:" + key)
    if value.get("frozen_before_outcomes") is not True:
        errors.append("frozen_before_outcomes_not_true")
    for item in value.get("t0095_reference", {}).get(
            "milestone_checkpoints", []):
        if item.get("manifest_admitted") is not False or \
                item.get("manifest_sha256") is not None:
            errors.append("fabricated_real_manifest_declaration")
    return {"pass": not errors, "errors": errors,
            "protocol_sha256": expected_digest,
            "canonical_actual_sha256": digest({
                key: val for key, val in value.items()
                if key != "protocol_sha256"})}


def _tokens_digest(tokens):
    return hashlib.sha256(
        json.dumps([int(x) for x in tokens], separators=(",", ":")).encode(
            "utf-8")).hexdigest()


def _fixture_prompt_tokens(family_id, context, seed):
    base = hashlib.sha256(
        f"{seed}:{family_id}:{context}".encode("utf-8")).digest()
    tokens = [1]  # BOS
    value = int.from_bytes(base[:4], "big")
    for index in range(context - 1):
        value = (1103515245 * value + 12345 + index * 17) & 0x7fffffff
        tokens.append(3 + (value % 250))  # synthetic token ids for vocab 264
    return tokens


def _fixture_counterfactual(tokens, seed, mode):
    out = list(tokens)
    if len(out) < 8:
        return out
    if mode == "swap":
        out[4], out[6] = out[6], out[4]
    elif mode == "absent":
        out[4:8] = [3 + (seed % 50)] * 4
    else:
        raise ValueError("unknown counterfactual mode")
    return out


def build_fixture_panel(panel_seed=PANEL_SEED):
    families = []
    specs = (
        ("fixture-en-family-a", "dev", "en", "synthetic_fixture", 42),
        ("fixture-pl-family-b", "held_authorized", "pl", "synthetic_fixture", 43),
    )
    for family_id, split, language, domain, seed in specs:
        family_digest = hashlib.sha256(
            f"T0108-fixture-family:{family_id}:{seed}".encode("utf-8")
        ).hexdigest()
        prompt_tokens, prompt_sha, swap_sha, absent_sha = {}, {}, {}, {}
        swap_tokens, absent_tokens = {}, {}
        gold_tokens, gold_sha = {}, {}
        for context in MANDATORY_CONTEXTS:
            tokens = _fixture_prompt_tokens(family_id, context, panel_seed)
            prompt_tokens[str(context)] = tokens
            prompt_sha[str(context)] = _tokens_digest(tokens)
            swapped = _fixture_counterfactual(tokens, seed, "swap")
            absent = _fixture_counterfactual(tokens, seed, "absent")
            swap_tokens[str(context)] = swapped
            absent_tokens[str(context)] = absent
            swap_sha[str(context)] = _tokens_digest(swapped)
            absent_sha[str(context)] = _tokens_digest(absent)
            gold = []
            value = int.from_bytes(hashlib.sha256(
                f"gold:{seed}:{family_id}:{context}".encode()).digest()[:4],
                "big")
            for index in range(GENERATED_BUDGET):
                value = (1664525 * value + 1013904223 + index) & 0x7fffffff
                # Fixture tokenizer byte tokens are ids 8..263.
                gold.append(8 + (value % 256))
            gold_tokens[str(context)] = gold
            gold_sha[str(context)] = _tokens_digest(gold)
        families.append({
            "family_id": family_id, "split": split, "language": language,
            "domain": domain, "family_digest": family_digest,
            "prompt_tokens": prompt_tokens,
            "prompt_sha256": prompt_sha,
            "counterfactual_swap_tokens": swap_tokens,
            "counterfactual_swap_sha256": swap_sha,
            "counterfactual_absent_tokens": absent_tokens,
            "counterfactual_absent_sha256": absent_sha,
            "gold_tokens": gold_tokens,
            "gold_sha256": gold_sha,
            "counterfactual_target_length": 4,
        })
    families.sort(key=lambda item: hashlib.sha256(
        f"{panel_seed}:{item['language']}:{item['family_id']}".encode(
            "utf-8")).hexdigest())
    payload = {
        "schema": PANEL_SCHEMA,
        "scope": "fixture",
        "panel_seed": int(panel_seed),
        "selection_method": PANEL_SELECTION_METHOD,
        "contains_sealed_split": False,
        "contains_raw_text": False,
        "contexts": list(MANDATORY_CONTEXTS),
        "optional_contexts": list(OPTIONAL_CONTEXTS),
        "counterfactual_policy": (
            "same prompt before divergence; matched target lengths; "
            "swap/absent needle; chance baseline; no all-one claim"),
        "no_outcome_selection": True,
        "frozen_before_outcomes": True,
        "families": families,
    }
    payload["panel_sha256"] = panel_digest(payload)
    return payload


def panel_digest(payload):
    clean = dict(payload)
    clean.pop("panel_sha256", None)
    return digest(clean)


def validate_panel(payload, protocol=None):
    errors = []
    if not isinstance(payload, dict):
        return {"pass": False, "errors": ["panel_not_object"]}
    if payload.get("schema") != PANEL_SCHEMA:
        errors.append("panel_schema_mismatch")
    if payload.get("panel_sha256") != panel_digest(payload):
        errors.append("panel_digest_mismatch")
    scope = payload.get("scope")
    if scope not in ("fixture", "authorized_real"):
        errors.append("panel_scope_invalid")
    if payload.get("contains_sealed_split") is not False:
        errors.append("sealed_split_declaration_rejected")
    if payload.get("contains_raw_text") is not False:
        errors.append("raw_text_declaration_rejected")
    if payload.get("no_outcome_selection") is not True:
        errors.append("outcome_selection_not_excluded")
    if payload.get("frozen_before_outcomes") is not True:
        errors.append("panel_not_frozen_before_outcomes")
    if payload.get("selection_method") != PANEL_SELECTION_METHOD:
        errors.append("panel_selection_method_mismatch")
    if payload.get("counterfactual_policy") != (
            "same prompt before divergence; matched target lengths; "
            "swap/absent needle; chance baseline; no all-one claim"):
        errors.append("counterfactual_policy_mismatch")
    contexts = payload.get("contexts")
    if not isinstance(contexts, list) or not all(
            c in MANDATORY_CONTEXTS or c in OPTIONAL_CONTEXTS
            for c in contexts):
        errors.append("panel_contexts_invalid")
    else:
        for context in MANDATORY_CONTEXTS:
            if context not in contexts:
                errors.append(f"missing_mandatory_context:{context}")
        if 1024 in contexts and scope == "fixture":
            errors.append("fixture_optional_context_requires_admission")
    families = payload.get("families")
    if not isinstance(families, list) or not families:
        errors.append("panel_families_missing")
        families = []
    seen_ids, seen_digests = set(), set()
    expected_order = []
    for index, family in enumerate(families):
        if not isinstance(family, dict):
            errors.append(f"family_{index}_not_object")
            continue
        family_id = family.get("family_id")
        if not isinstance(family_id, str) or not family_id.strip():
            errors.append(f"family_{index}_id_missing")
        elif family_id in seen_ids:
            errors.append(f"duplicate_family_id:{family_id}")
        else:
            seen_ids.add(family_id)
        family_digest_value = family.get("family_digest")
        if not isinstance(family_digest_value, str) or len(
                family_digest_value) != 64:
            errors.append(f"family_{index}_digest_invalid")
        elif family_digest_value in seen_digests:
            errors.append(f"duplicate_family_digest:{family_digest_value}")
        else:
            seen_digests.add(family_digest_value)
        if family.get("split") not in ALLOWED_SPLITS:
            errors.append(f"family_{index}_split_rejected")
        if family.get("language") not in ("en", "pl"):
            errors.append(f"family_{index}_language_invalid")
        if not isinstance(family.get("domain"), str) or not family.get(
                "domain").strip():
            errors.append(f"family_{index}_domain_missing")
        for context in MANDATORY_CONTEXTS:
            key = str(context)
            tokens = family.get("prompt_tokens", {}).get(key)
            if not isinstance(tokens, list) or len(tokens) != context:
                errors.append(f"family_{index}_prompt_{context}_length")
                continue
            if not all(type(t) is int and t >= 0 for t in tokens):
                errors.append(f"family_{index}_prompt_{context}_token_type")
            if _tokens_digest(tokens) != family.get(
                    "prompt_sha256", {}).get(key):
                errors.append(f"family_{index}_prompt_{context}_digest")
            for mode in ("swap", "absent"):
                cf = family.get(f"counterfactual_{mode}_tokens", {}).get(key)
                if not isinstance(cf, list) or len(cf) != context:
                    errors.append(f"family_{index}_{mode}_{context}_length")
                elif _tokens_digest(cf) != family.get(
                        f"counterfactual_{mode}_sha256", {}).get(key):
                    errors.append(f"family_{index}_{mode}_{context}_digest")
                elif cf == tokens:
                    errors.append(f"family_{index}_{mode}_{context}_unchanged")
            gold = family.get("gold_tokens", {}).get(key)
            if not isinstance(gold, list) or len(gold) < GENERATED_BUDGET:
                errors.append(f"family_{index}_gold_{context}_length")
            elif not all(type(t) is int and t >= 0 for t in gold):
                errors.append(f"family_{index}_gold_{context}_token_type")
            elif _tokens_digest(gold) != family.get(
                    "gold_sha256", {}).get(key):
                errors.append(f"family_{index}_gold_{context}_digest")
        expected_order.append(family_id)
    if expected_order:
        ranked = sorted(families, key=lambda item: hashlib.sha256(
            f"{payload.get('panel_seed')}:{item.get('language')}:"
            f"{item.get('family_id')}".encode("utf-8")).hexdigest())
        if [item.get("family_id") for item in ranked] != expected_order:
            errors.append("panel_order_not_deterministic_ranked")
    if scope == "authorized_real":
        for language in ("en", "pl"):
            count = sum(1 for family in families
                        if family.get("language") == language)
            minimum = PLANNED_FAMILIES_PER_LANGUAGE_CONTEXT
            if count < minimum:
                errors.append(
                    f"insufficient_authorized_families:{language}:{count}<{minimum}")
    if scope == "fixture":
        if payload.get("panel_seed") != PANEL_SEED:
            # fixture profile may vary seed for tests, still recorded
            pass
    return {
        "pass": not errors, "errors": errors,
        "panel_sha256": payload.get("panel_sha256"),
        "canonical_actual_sha256": panel_digest(payload) if isinstance(
            payload, dict) else None,
        "scope": scope,
        "contexts": contexts,
        "family_count": len(families),
        "family_ids": expected_order,
        "splits": sorted({family.get("split") for family in families
                          if isinstance(family, dict)}),
        "sealed_split_used": any(
            family.get("split") not in ALLOWED_SPLITS
            for family in families if isinstance(family, dict)),
    }


def report_schema():
    """Frozen JSON report schema contract for paired workbench output."""
    return {
        "schema": "splot-T0108-report-schema-v1",
        "report_schema": REPORT_SCHEMA,
        "cost_schema": COST_SCHEMA,
        "required_top_level": [
            "schema", "protocol_sha256", "panel_sha256", "profile",
            "checkpoint_records", "rows", "paired_report", "cost_plan",
            "variants", "limitations", "no_learned_or_benchmark_claim"],
        "required_row_fields": [
            "checkpoint_id", "family_id", "context", "variant", "repeat",
            "status", "planned_tokens", "committed_tokens", "eos_committed",
            "exact_transaction_pass", "timing_allowed", "counts",
            "tokens_sha256", "teacher_forced_ntp", "teacher_forced_a2",
            "greedy_acceptance", "intrinsic_a2_accuracy", "routes",
            "failure_reasons", "missing_reason"],
        "status_values": ["passed", "failed", "blocked", "unavailable", "missing"],
        "paired_required_fields": [
            "bootstrap_seed", "bootstrap_draws", "contexts", "complete_rows",
            "planned_rows", "missing_rows", "failed_rows", "unavailable_rows",
            "per_context", "maturity_differences", "practical_gate"],
        "no_silent_pooling_or_zero_fill": True,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--panel-out", default=None)
    parser.add_argument("--schema-out", default=None)
    args = parser.parse_args(argv)
    protocol = frozen_protocol()
    write_json_atomic(args.out, protocol)
    validation = validate_protocol(protocol)
    if args.panel_out:
        panel = build_fixture_panel()
        panel_validation = validate_panel(panel, protocol)
        write_json_atomic(args.panel_out, panel)
        print(json.dumps({"protocol_sha256": protocol["protocol_sha256"],
                          "protocol_valid": validation["pass"],
                          "panel_sha256": panel["panel_sha256"],
                          "panel_valid": panel_validation["pass"]},
                         sort_keys=True))
    else:
        print(json.dumps({"protocol_sha256": protocol["protocol_sha256"],
                          "protocol_valid": validation["pass"]},
                         sort_keys=True))
    if args.schema_out:
        write_json_atomic(args.schema_out, report_schema())
    return 0 if validation["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
