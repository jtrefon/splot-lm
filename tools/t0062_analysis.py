"""T0062 analysis: bottleneck leverage, candidate effect and roadmap."""
from __future__ import annotations

import json
import statistics
from pathlib import Path


ROOT = Path("/home/jack/splot-T0062-scratch/attempt-001")


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def gdn_seconds(profile):
    return {
        "forward": sum(v["forward_seconds"] for k, v in
                       profile["module_inclusive"].items() if k.startswith("gdn")),
        "backward": sum(v["backward_seconds"] for k, v in
                        profile["module_inclusive"].items() if k.startswith("gdn")),
    }


def module_seconds(profile, prefix):
    return {
        "forward": sum(v["forward_seconds"] for k, v in
                       profile["module_inclusive"].items() if k.startswith(prefix)),
        "backward": sum(v["backward_seconds"] for k, v in
                        profile["module_inclusive"].items() if k.startswith(prefix)),
    }


def profile_summary(reference, candidate):
    ref_gdn = gdn_seconds(reference)
    cand_gdn = gdn_seconds(candidate)
    ref_attention = module_seconds(reference, "gqa")
    ref_moe = module_seconds(reference, "moe")
    step = reference["step_seconds"]["median"]
    gdn_total = ref_gdn["forward"] + ref_gdn["backward"]
    return {
        "shape": reference["shape"],
        "reference_step_seconds": step,
        "candidate_step_seconds": candidate["step_seconds"]["median"],
        "speedup": step / candidate["step_seconds"]["median"],
        "reduction_fraction": 1 - candidate["step_seconds"]["median"] / step,
        "reference_tokens_per_second": reference["tokens_per_second"],
        "candidate_tokens_per_second": candidate["tokens_per_second"],
        "reference_gdn": ref_gdn,
        "candidate_gdn": cand_gdn,
        "gdn_share_of_step": gdn_total / step,
        "amdahl_gdn_elimination_bound": 1 / (1 - gdn_total / step),
        "attention": ref_attention,
        "moe": ref_moe,
        "optimizer_seconds": reference["components"]["optimizer_seconds"],
        "check_seconds": reference["components"]["check_seconds"],
        "forward_exclusive_seconds": reference["forward_exclusive_seconds"],
        "backward_exclusive_seconds": reference["backward_exclusive_seconds"],
        "peak_allocated_reference": reference["peak_cuda_allocated_bytes"],
        "peak_allocated_candidate": candidate["peak_cuda_allocated_bytes"],
        "peak_reserved_reference": reference["peak_cuda_reserved_bytes"],
        "peak_reserved_candidate": candidate["peak_cuda_reserved_bytes"],
        "delta_calls": reference["delta_calls"],
        "estimated_delta_io_bytes": reference["estimated_delta_io_bytes"],
        "gpu_utilization_snapshot_reference": reference["gpu_utilization_snapshot"],
        "gpu_utilization_snapshot_candidate": candidate["gpu_utilization_snapshot"],
        "candidate_graph_calls": candidate["candidate"]["graph_calls"],
        "candidate_fallback_calls": candidate["candidate"]["fallback_calls"],
        "candidate_pool_size": candidate["candidate"]["pool_size"],
        "candidate_capture_seconds": candidate["candidate"]["capture_seconds"],
    }


def main():
    reference = load(ROOT / "reference-128/run.json")
    candidate = load(ROOT / "candidate-128-p48/run.json")
    ref512 = load(ROOT / "profile-ref-512/profile.json")
    cand512 = load(ROOT / "profile-cand-512/profile.json")
    ref2048 = load(ROOT / "profile-ref-2048/profile.json")
    cand2048 = load(ROOT / "profile-cand-2048/profile.json")
    correctness = load(ROOT / "correctness/correctness.json")
    reference_resume = load(ROOT / "reference-resume/resume-diagnostic.json")
    t0060_corpus = load(Path("/home/jack/Projects/splot-lm/experiments/results/T0060/attempt-001/corpus.json"))
    t0060_sources = load(Path("/home/jack/Projects/splot-lm/experiments/results/T0060/attempt-001/source-registry.json"))
    steady = reference["steady_step_seconds"]["median"]
    candidate_steady = candidate["steady_step_seconds"]["median"]
    harness = {
        "reference_mean_seconds_per_step": {
            key: reference[f"{key}_sum"] / reference["updates"]
            for key in ("data_seconds", "forward_seconds", "backward_seconds",
                        "optimizer_seconds", "check_seconds", "log_seconds",
                        "end_to_end_seconds")
        },
        "fractions_of_end_to_end": {
            key: reference[f"{key}_sum"] / reference["end_to_end_seconds_sum"]
            for key in ("data_seconds", "forward_seconds", "backward_seconds",
                        "optimizer_seconds", "check_seconds", "log_seconds")
        },
        "note": ("Finite checks and label logging are measured separately; "
                 "data/stream time is outside the update timer but inside the "
                 "end-to-end timer. No fail-closed check was removed."),
    }
    matched = {
        "updates": reference["updates"],
        "unique_blocks": reference["unique_blocks"],
        "reference_panel_bpb": reference["final_panel_bpb"],
        "candidate_panel_bpb": candidate["final_panel_bpb"],
        "panel_delta_bpb": candidate["final_panel_bpb"] - reference["final_panel_bpb"],
        "reference_model_digest": reference["final_model_digest"],
        "candidate_model_digest": candidate["final_model_digest"],
        "model_bitwise_equal": reference["final_model_digest"] == candidate["final_model_digest"],
        "optimizer_bitwise_equal": reference["final_optimizer_digest"] == candidate["final_optimizer_digest"],
        "reference_median_end_to_end_seconds": steady,
        "candidate_median_end_to_end_seconds": candidate_steady,
        "speedup": steady / candidate_steady,
        "reduction_fraction": 1 - candidate_steady / steady,
        "reference_peak_allocated_bytes": reference["peak_cuda_allocated_bytes"],
        "candidate_peak_allocated_bytes": candidate["peak_cuda_allocated_bytes"],
        "reference_peak_reserved_bytes": reference["peak_cuda_reserved_bytes"],
        "candidate_peak_reserved_bytes": candidate["peak_cuda_reserved_bytes"],
        "graph_calls": candidate["candidate"]["graph_calls"],
        "fallback_calls": candidate["candidate"]["fallback_calls"],
        "graph_coverage_fraction": candidate["candidate"]["graph_calls"]
        / candidate["candidate"]["calls"],
        "candidate_capture_seconds": candidate["candidate"]["capture_seconds"],
        "routing": candidate["routing"],
        "harness": harness,
    }
    result = {
        "schema": "splot-t0062-analysis-v1",
        "corpus": {
            "manifest_sha256": t0060_corpus["manifest_sha256"],
            "tokenizer_artifact_sha256": t0060_corpus["tokenizer_artifact_sha256"],
            "train_content_targets": t0060_corpus["counts"]["train"]["content_tokens"],
            "eligible_documents": t0060_sources["eligible_documents"],
            "excluded_unresolved_documents": t0060_sources["excluded_unresolved_documents"],
            "test_sealed": t0060_corpus["test_sealed"],
            "note": "T0060 verified cohort/config/checkpoints reused read-only; no new corpus or tokenizer.",
        },
        "profile": {
            "t512": profile_summary(ref512, cand512),
            "t2048": profile_summary(ref2048, cand2048),
        },
        "matched_learning": matched,
        "candidate_correctness": correctness,
        "reference_resume": {
            "passed": reference_resume["passed"],
            "model_equal": reference_resume["model_equal_final"],
            "optimizer_equal": reference_resume["optimizer_equal_final"],
            "two_fresh_replays_equal": reference_resume["two_fresh_replays_equal"],
            "rng_equal": reference_resume["rng_equal_final"],
            "note": "Rechecked after matched learning; T0060 reference resume was the pre-existing same-path qualification.",
        },
        "bottleneck_ranking": [
            {"rank": 1, "mechanism": "GDN delta forward/backward",
             "t512_share": (gdn_seconds(ref512)["forward"] + gdn_seconds(ref512)["backward"])
             / ref512["step_seconds"]["median"],
             "t2048_share": (gdn_seconds(ref2048)["forward"] + gdn_seconds(ref2048)["backward"])
             / ref2048["step_seconds"]["median"],
             "decision": "selected; exact eager-kernel CUDA graph pool"},
            {"rank": 2, "mechanism": "GQA attention",
             "t512_share": (module_seconds(ref512, "gqa")["forward"]
                            + module_seconds(ref512, "gqa")["backward"])
             / ref512["step_seconds"]["median"],
             "decision": "not selected; smaller Amdahl leverage"},
            {"rank": 3, "mechanism": "routed MoE dispatch/GEMMs",
             "t512_share": (module_seconds(ref512, "moe")["forward"]
                            + module_seconds(ref512, "moe")["backward"])
             / ref512["step_seconds"]["median"],
             "decision": "not selected; T0052 grouped dispatch already ~0.88%"},
            {"rank": 4, "mechanism": "Muon/AdamW optimizer",
             "t512_share": ref512["components"]["optimizer_seconds"]
             / ref512["step_seconds"]["median"],
             "decision": "not selected; architecture candidate required"},
            {"rank": 5, "mechanism": "finite checks and logging",
             "t512_share": (ref512["components"]["check_seconds"]
                            + harness["reference_mean_seconds_per_step"]["log_seconds"])
             / ref512["step_seconds"]["median"],
             "decision": "retained fail-closed; not the candidate"},
        ],
        "selected_candidate": {
            "name": "bounded CUDA-graph pool for exact GDN delta_chunk64",
            "opt_in": "tools/t0062_delta_graph.py; default off",
            "mechanism": ("Capture the same eager delta_chunk64 forward/backward "
                          "for fixed 512/2048-token shapes; each graph owns static "
                          "buffers; no graph is reused within a step."),
            "arithmetic": "unchanged eager kernels; bitwise output/state/grads",
            "fallback": "shorter document runs, eval/no-grad, unsupported shapes",
            "rejected": [
                "larger GDN chunks (T0054; faster but step gate 2.6e-4)",
                "Inductor GDN compile (1.85x but step gate 6.3e-5 > 1e-5)",
                "shared per-function CUDA graph (backward reused last static inputs; wrong gradients)",
                "whole-step CUDA graph (capture rejected by segments().tolist())",
                "grouped MoE dispatch (T0052; 0.88% update reduction)",
            ],
        },
        "roadmap": {
            "next_highest_leverage": (
                "Extend the bitwise graph-pool approach to the remaining short-document "
                "GDN runs (per-length pools or a reviewed padded-bucket kernel), then "
                "GQA attention. Success threshold: >=20% additional median end-to-end "
                "update-time reduction with step relative L2 <=1e-5 and unchanged BPB."),
            "reference_cost_context": (
                "T0060 measured the reference SPLOT update at ~5.305x the dense update "
                "time; this candidate reduces the reference by 32.8% on mixed documents "
                "and 42.3% on the all-512 profile, but does not establish sparse-vs-dense "
                "parity or a theoretical sparse benefit."),
            "explicitly_not": "100M training, dense repeat-epoch campaign, architecture default change, test metric or adoption.",
        },
        "limitations": [
            "Only fixed 512/2048-token runs use graphs; shorter runs fall back, so mixed-document coverage is 53.2% of delta calls.",
            "Candidate reserved memory is higher (7.10 GB vs 5.14 GB mixed; 13.18 GB vs 6.18 GB at T2048); allocated memory is 5.18 GB vs 4.85 GB mixed.",
            "Graph capture and first-call overhead are reported separately; steady-state medians exclude capture.",
            "Reference resume was rechecked after matched learning, not freshly before it; T0060 had the same-path pre-existing qualification.",
            "T512/T2048 profiles use the T0060 checkpoint and fixed batches; no test split was read.",
        ],
        "test_metric": False,
    }
    write(ROOT / "analysis/analysis.json", result)
    print(json.dumps({
        "matched": {k: matched[k] for k in ("reference_panel_bpb", "candidate_panel_bpb",
                                            "model_bitwise_equal", "optimizer_bitwise_equal",
                                            "reference_median_end_to_end_seconds",
                                            "candidate_median_end_to_end_seconds",
                                            "speedup", "reduction_fraction",
                                            "graph_coverage_fraction")},
        "t512": {k: result["profile"]["t512"][k] for k in ("speedup", "reduction_fraction",
                                                          "gdn_share_of_step",
                                                          "peak_reserved_reference",
                                                          "peak_reserved_candidate")},
        "t2048": {k: result["profile"]["t2048"][k] for k in ("speedup", "reduction_fraction",
                                                            "gdn_share_of_step",
                                                            "peak_reserved_reference",
                                                            "peak_reserved_candidate")},
    }, indent=2))


if __name__ == "__main__":
    main()
