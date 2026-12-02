"""T0073 identity preflight and matched six-arm plan/config preparation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0073_common as common
import corpus_bridge_v4 as bridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--content", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("preflight output must be empty")
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    if dataset.manifest_sha256 != common.MANIFEST:
        raise RuntimeError("manifest pin mismatch")
    panel = common.panel_preflight(dataset, args.panel, args.prompts)
    content = common.load_content(args.content)
    identity = {"schema": "splot-t0073-identity-v1",
                "manifest_sha256": dataset.manifest_sha256,
                "tokenizer_sha256": common.TOKENIZER,
                "config_pin": common.CONFIG_PIN,
                "panel": panel, "content_map_sha256": common.raw_sha(args.content),
                "content_blocks": len(content), "seeds": [42, 43, 44],
                "arms": ["I0", "I1"], "target": common.TARGET,
                "max": common.MAX}
    plans = {}
    configs = {}
    for seed in (42, 43, 44):
        plan, total = common.plan_for(dataset, content, seed)
        summary = common.plan_summary(plan, total)
        plan_path = out / f"plan-seed{seed}.json"
        common.write_json(plan_path, {"seed": seed, "schema": "splot-t0073-plan-v1",
                                      "summary": summary, "plan": plan})
        plans[seed] = {"path": str(plan_path), "summary": summary}
        for arm in ("I0", "I1"):
            config = common.derive_config(args.base_config, seed, arm)
            config_path = out / f"config-{arm}-seed{seed}.json"
            common.write_json(config_path, config)
            configs[(seed, arm)] = {"path": str(config_path),
                                    "sha256": common.canonical_sha(config)}
        # Only the injection fields may differ within a seed pair.
        a = json.loads((out / f"config-I0-seed{seed}.json").read_text())
        b = json.loads((out / f"config-I1-seed{seed}.json").read_text())
        diffs = []

        def walk(x, y, path=""):
            if isinstance(x, dict) and isinstance(y, dict):
                if set(x) != set(y):
                    raise RuntimeError(f"config structure mismatch at {path}")
                for key in sorted(x):
                    walk(x[key], y[key], f"{path}.{key}" if path else key)
            elif x != y:
                diffs.append(path)
        walk(a, b)
        allowed = {"recurrence.injection", "recurrence.injection_strength"}
        if set(diffs) - allowed:
            raise RuntimeError(f"unapproved config difference: {diffs}")
        pair = common.pair_identity({"I0": a, "I1": b}, seed)
        identity[f"pair_seed{seed}"] = {"config_diffs": diffs,
                                        "allowed_diffs": sorted(allowed),
                                        "initial_identity": pair}
        if not pair["passed"]:
            raise RuntimeError(f"initial parameter identity failed for seed {seed}")
    identity["plans"] = {str(k): v for k, v in plans.items()}
    identity["configs"] = {f"{seed}-{arm}": v for (seed, arm), v in configs.items()}
    identity["passed"] = True
    common.write_json(out / "identity.json", identity)
    print(json.dumps({"passed": True,
                      "plans": {str(k): v["summary"] for k, v in plans.items()},
                      "panel": panel,
                      "configs": {f"{s}-{a}": v["sha256"] for (s, a), v in configs.items()}},
                     indent=2))


if __name__ == "__main__":
    main()
