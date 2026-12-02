"""T0073 independent-process 2+2 resume qualification parent."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def run(args):
    subprocess.run([sys.executable, str(TOOLS / "t0073_resume_child.py"), *args],
                   check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--preflight-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("resume output must be empty")
    plan = args.preflight_dir / "plan-seed42.json"
    common = ["--dataset-root", str(args.dataset_root),
              "--manifest-sha256", args.manifest_sha256,
              "--plan", str(plan), "--device", args.device]
    result = {"schema": "splot-t0073-resume-v1", "arms": {}}
    for arm in ("I0", "I1"):
        config = args.preflight_dir / f"config-{arm}-seed42.json"
        base = ["--config", str(config), *common]
        continuous = out / f"{arm}-continuous.json"
        first = out / f"{arm}-first.json"
        second = out / f"{arm}-second.json"
        mid = out / f"{arm}-mid.pt"
        run([*base, "--phase", "continuous", "--out", str(continuous)])
        run([*base, "--phase", "first", "--checkpoint", str(mid),
             "--out", str(first)])
        run([*base, "--phase", "second", "--checkpoint", str(mid),
             "--out", str(second)])
        a = json.loads(continuous.read_text())["digests"]
        b = json.loads(second.read_text())["digests"]
        arm_result = {"model_equal": a["model"] == b["model"],
                      "optimizer_equal": a["optimizer"] == b["optimizer"],
                      "rng_equal": a["rng"] == b["rng"],
                      "continuous": a, "resumed": b}
        arm_result["passed"] = all(arm_result[k] for k in
                                   ("model_equal", "optimizer_equal", "rng_equal"))
        result["arms"][arm] = arm_result
    result["passed"] = all(v["passed"] for v in result["arms"].values())
    (out / "resume.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"],
                      "arms": {k: {x: v[x] for x in
                                   ("model_equal", "optimizer_equal",
                                    "rng_equal", "passed")}
                               for k, v in result["arms"].items()}}, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
