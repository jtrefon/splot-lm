"""Verify that the frozen /009 inputs and evidence remain byte-unchanged.

The confirmation task must never overwrite the exploratory /009 configs or REP
tree, the original/late M0 criteria or the reviewed /009 specification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0090_learning_common as common

PRESERVED_PATHS = (
    "experiments/configs/T0090/study.json",
    "experiments/configs/T0090/config-I0.json",
    "experiments/configs/T0090/config-M0.json",
    "experiments/configs/T0090/config-C0.json",
    "experiments/results/T0090/attempt-009",
    "research/evaluation/t0090-m0-preregistration.md",
    "research/evaluation/t0090-m0-late-benefit-supplement.md",
    "experiments/tasks/T0090-engram-cuda-learning.md",
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tree_hash(root):
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rows.append({
                "path": str(path.relative_to(root)),
                "sha256": _sha(path),
                "bytes": path.stat().st_size,
            })
    digest = hashlib.sha256(
        common.canonical(rows).encode("utf-8")).hexdigest()
    return {"sha256": digest, "files": rows}


def run(args):
    study = common.load(args.study)
    expected = study["preservation"]
    checks = {}
    actual = {}
    for arm in common.ARMS:
        path = Path(f"experiments/configs/T0090/config-{arm}.json")
        actual[str(path)] = _sha(path)
        checks[f"config-{arm}"] = (
            actual[str(path)] == expected["t0090_009_configs_sha256"][arm])
    study_path = Path("experiments/configs/T0090/study.json")
    actual[str(study_path)] = _sha(study_path)
    checks["study"] = (
        actual[str(study_path)] == expected["t0090_009_study_sha256"])
    result_path = Path("experiments/results/T0090/attempt-009/result.json")
    actual[str(result_path)] = _sha(result_path)
    checks["attempt_result"] = (
        actual[str(result_path)] == expected[
            "t0090_009_attempt_result_sha256"])
    prereg = Path("research/evaluation/t0090-m0-preregistration.md")
    actual[str(prereg)] = _sha(prereg)
    checks["original_preregistration"] = (
        actual[str(prereg)] == expected[
            "t0090_m0_preregistration_sha256"])
    late = Path("research/evaluation/t0090-m0-late-benefit-supplement.md")
    actual[str(late)] = _sha(late)
    checks["late_supplement"] = (
        actual[str(late)] == expected[
            "t0090_m0_late_supplement_sha256"])
    tree = _tree_hash(Path("experiments/results/T0090/attempt-009"))
    diff = subprocess.run(
        ["git", "diff", "--quiet", args.base_commit, "--",
         *PRESERVED_PATHS], text=True, capture_output=True)
    result = {
        "schema": "splot-t0090-confirmation-preservation-v1",
        "task": "T0090",
        "attempt": "011",
        "base_commit": args.base_commit,
        "expected": expected,
        "actual": actual,
        "attempt_009_tree": tree,
        "checks": checks,
        "git_diff_quiet_exit": diff.returncode,
        "git_diff_stdout": diff.stdout[-2000:],
        "git_diff_stderr": diff.stderr[-2000:],
        "passed": all(checks.values()) and diff.returncode == 0,
        "note": (
            "New /011 configs/evidence are separate; the preserved /009 "
            "configs, REP tree, original/late criteria and /009 task "
            "specification are not edited."),
    }
    common.write(args.out, result)
    print(json.dumps({
        "passed": result["passed"],
        "checks": checks,
        "git_diff_quiet_exit": diff.returncode,
        "attempt_009_tree_sha256": tree["sha256"],
    }, indent=2))
    return 0 if result["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
