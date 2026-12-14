#!/usr/bin/env python3
"""Assemble the single T0106 REP record from A/B stage work."""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "tools" / "rep"))
import t0105_eval as t5
import t0102_eval as t2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--out", required=True); p.add_argument("--source", required=True)
    p.add_argument("--focused"); p.add_argument("--ci")
    a = p.parse_args()
    work_a = Path(a.a); work_b = Path(a.b); out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in out.iterdir():
        if path.is_file(): path.unlink()
    files = ("a-sample.json", "a-oracle.json", "a-operator.json", "a-summary.json")
    for name in files:
        (out / name).write_bytes((work_a / name).read_bytes())
    for name in ("b-bpb.json", "b-retrieval.json", "b-runs.json", "b-protocol.json", "b-summary.json", "b-physical.json", "b-supervisor.json", "b-telemetry.jsonl"):
        if (work_b / name).is_file():
            (out / name).write_bytes((work_b / name).read_bytes())
    # Sanitize any child stderr that included private paths.
    runs = json.loads((out / "b-runs.json").read_text())
    for run in runs:
        if "stderr" in run:
            run["stderr"] = t2.sanitize(run["stderr"], str(ROOT), str(Path.home()))
    (out / "b-runs.json").write_text(json.dumps(runs, indent=2) + "\n")
    # Identity without any model compute.
    inputs = t5.load_inputs("/Users/jack/Projects/splot-lm-local/T0106/inputs.json")
    verified = t5.verify_all(inputs)
    t2.write_json(out / "identity.json", verified["identity"])
    t2.write_json(out / "panel.json", verified["panel"])
    t2.write_json(out / "split.json", verified["split"])
    t2.write_json(out / "environment.json", {
        "schema": "splot-T0106-environment-v1",
        "python": sys.version.split()[0], "platform": __import__("platform").platform(),
        "torch": __import__("torch").__version__, "device": "cpu",
        "threads": 1, "created_utc": t2.utc()})
    t2.write_json(out / "a-resource.json", {
        "schema": "splot-T0106-a-resource-v1",
        "status": "foreground_no_independent_supervisor",
        "elapsed_seconds": json.loads((out / "a-summary.json").read_text())["elapsed_seconds"],
        "note": "Stage A ran as a single foreground process; B has the independent supervisor."})
    t2.write_json(out / "c-status.json", {
        "schema": "splot-T0106-c-status-v1", "status": "not_run",
        "reason": "Stage B stopped on swap growth; no C compute attempted."})
    bsup = json.loads((out / "b-supervisor.json").read_text())
    bsummary = json.loads((out / "b-summary.json").read_text())
    oracle = json.loads((out / "a-oracle.json").read_text())["rows"]
    operator = json.loads((out / "a-operator.json").read_text())
    a_summary = json.loads((out / "a-summary.json").read_text())
    checks = {}
    checks["preservation"] = {"status": "passed" if t2.scope_check(("tools/t0106", "tests/test_t0106", "experiments/results/T0106", "experiments/results/INDEX.md"))["pass"] else "failed", "detail": "Only T0106 task-local code/tests and the final REP evidence changed.", "evidence": ["scope.json"] if False else ["a-summary.json"]}
    checks["identity"] = {"status": "passed" if verified["identity"].get("identity_sha256") else "failed", "detail": "T0099 checkpoints, tokenizer, corpus, shards and schedule re-verified.", "evidence": ["identity.json"]}
    checks["a_sample"] = {"status": "passed" if len(oracle) == 42 else "blocked", "detail": "42 pinned cells: T0105 failures/matched plus extra unused-dev EN families.", "evidence": ["a-sample.json"]}
    checks["a_oracle"] = {"status": "passed" if all(r["counts_match"] and r["stable_count_identity"] and r["stable_d0038_pass"] for r in oracle) else "failed", "detail": "Fail-closed replay, A2/NTP controls, count/trace identity and candidate D0038 pass on 42 cells.", "evidence": ["a-oracle.json"]}
    checks["a_operator"] = {"status": "passed" if operator.get("operator") else "failed", "detail": "Operator-level divergence located; first difference is prelude GQA, not the first sorted cache key.", "evidence": ["a-operator.json"]}
    checks["a_candidate"] = {"status": "passed" if a_summary.get("candidate_pass") else "failed", "detail": "T0105 serial candidate exact at every sampled cell; hybrid blocked before implementation.", "evidence": ["a-summary.json", "a-operator.json"]}
    checks["a_cost"] = {"status": "blocked", "detail": "No hybrid cost claim; T0105 serial candidate timing is negative and hybrid was blocked.", "evidence": ["a-operator.json"]}
    checks["b_protocol"] = {"status": "blocked", "detail": "Predeclared 4 families/language/context and contexts 512/1024; 75/288 children completed before swap stop.", "evidence": ["b-protocol.json", "b-summary.json"]}
    checks["b_retention"] = {"status": "blocked", "detail": "Partial 147M 512 cells only; 100M and most 1024 arms incomplete; no learned qualification.", "evidence": ["b-bpb.json", "b-summary.json"]}
    checks["b_controls"] = {"status": "blocked", "detail": "Controls incomplete; 75/50 budgets did not bind at 512, 1024 only partial.", "evidence": ["b-bpb.json"]}
    checks["b_retrieval"] = {"status": "blocked", "detail": "32 retrieval rows, all arms 1.0; probe not discriminative and sample incomplete.", "evidence": ["b-retrieval.json"]}
    checks["b_physical"] = {"status": "blocked", "detail": "Completed children within caps, but matrix incomplete; no physical-budget claim.", "evidence": ["b-physical.json"]}
    checks["b_cost"] = {"status": "blocked", "detail": "No fair speed claim from incomplete B.", "evidence": ["b-summary.json"]}
    checks["c_optional"] = {"status": "blocked", "detail": "Not run because B stopped on swap growth.", "evidence": ["c-status.json"]}
    checks["resource_safety"] = {"status": "blocked", "detail": "A foreground no supervisor; B supervisor stopped on swap_growth at 75/288 children; no cap bypassed.", "evidence": ["b-supervisor.json", "b-telemetry.jsonl", "a-resource.json"]}
    # privacy and regression after other artifacts
    focused = json.loads(Path(a.focused).read_text()) if a.focused else None
    ci = json.loads(Path(a.ci).read_text()) if a.ci else None
    regression = {"schema": "splot-T0106-regression-v1", "focused": focused, "ci": ci, "created_utc": t2.utc()}
    regression["pass"] = bool(focused and focused.get("status") == "passed" and ci and ci.get("status") == "passed")
    t2.write_json(out / "regression.json", regression)
    checks["regression"] = {"status": "passed" if regression["pass"] else "blocked", "detail": "Focused tests and full CPU/REP CI at tested source.", "evidence": ["regression.json"]}
    metrics = []
    for line in (work_a / "a-metrics.jsonl").read_text().splitlines():
        if line.strip(): metrics.append(json.loads(line))
    for run in runs:
        metrics.append({"stage": "B", **run})
    (out / "metrics.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in metrics))
    (out / "execution.log").write_text(
        "T0106 stages A/B/C\n"
        f"A: {len(oracle)} cells, elapsed {a_summary.get('elapsed_seconds')} s, operator {bool(operator.get('operator'))}\n"
        f"B: {len(runs)}/288 children, {len(json.loads((out/'b-bpb.json').read_text())['rows'])} BPB rows, supervisor {bsup.get('status')} {bsup.get('stop_reason')}\n"
        "C: not run (B resource stop)\n")
    # privacy scan after all non-result files
    privacy = t2.privacy_scan(out)
    t2.write_json(out / "privacy-check.json", privacy)
    checks["privacy"] = {"status": "passed" if privacy.get("pass") else "failed", "detail": "No raw corpus text/tokens, weights, logits, routes or private paths.", "evidence": ["privacy-check.json"]}
    order = ("preservation", "identity", "a_sample", "a_oracle", "a_operator", "a_candidate", "a_cost", "b_protocol", "b_retention", "b_controls", "b_retrieval", "b_physical", "b_cost", "c_optional", "resource_safety", "privacy", "regression")
    detailed = ("# T0106/001 — chained Mac efficiency research\n\n"
        "Status: **blocked** (structural; not scientific acceptance).\n\n"
        "## Stage A\n"
        f"- 42 pinned cells, fail-closed oracle: {sum(1 for r in oracle if r['counts_match'])}/42 count matches; candidate D0038 {sum(1 for r in oracle if r['stable_d0038_pass'])}/42.\n"
        f"- Operator first difference: {operator.get('operator',{}).get('first_operator')}.\n"
        "- Hybrid two-token path blocked before implementation; no speed claim.\n\n"
        "## Stage B\n"
        f"- 75/288 bounded children completed; supervisor stopped on `{bsup.get('stop_reason')}`. 100M and most 1024 arms incomplete; 4 families/language/context, below the >=16 target.\n"
        "- Completed 147M/512 cells are within physical caps; 75/50 budgets did not bind at 512. No learned-context claim.\n\n"
        "## Stage C\n- Not run: B stopped on swap growth.\n\n"
        "Native MTP is retained regardless of this result. No training, default change, checkpoint transfer or Linux work.\n")
    (out / "summary.md").write_text(detailed)
    files_map = {path.name: sha(path) for path in sorted(out.iterdir()) if path.is_file() and path.name != "result.json"}
    result = {"schema_version": 1, "task_id": "T0106", "attempt": 1,
              "task_commit": "0ed5dbda5bbb8344bf5e11963c639a016484ed19",
              "source_commit": a.source, "tested_commit": a.source,
              "status": "blocked", "checks": {k: checks[k] for k in order},
              "deviations": ["Stage A hybrid not implemented; blocker isolated.",
                             "Stage B stopped on swap growth; sample partial.",
                             "Stage C not run."],
              "limitations": ["T0099 partial exposure weights.",
                              "B sample is partial (4 families/language/context, 75/288 children).",
                              "No architecture rejection; native MTP retained.",
                              "No speed, learned-context or adoption claim."],
              "external_artifacts": [], "files": files_map}
    t2.write_json(out / "result.json", result)


if __name__ == "__main__":
    main()
