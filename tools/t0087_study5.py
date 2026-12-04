"""Freeze the prospective matched 100M study inputs without authorizing training."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               ensure_ascii=False, allow_nan=False) + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule-summary", required=True, type=Path)
    parser.add_argument("--i0-config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dense-config-out", type=Path)
    args = parser.parse_args()
    schedule = load(args.schedule_summary)
    if schedule.get("schema") != "splot-t0087-executable-schedule-v1":
        raise SystemExit("unexpected schedule summary")
    if schedule.get("content_tokens") != 100_000_000:
        raise SystemExit("schedule does not match the reviewed 100M plan")
    if not schedule.get("blocks") or not schedule.get("updates"):
        raise SystemExit("schedule is incomplete")
    i0 = load(args.i0_config)
    dense = copy.deepcopy(i0)
    dense["model_family"] = "dense-ntp"
    dense["training"]["mode"] = "A0"
    dense["training"]["loops"] = 1
    dense["training"]["depth_weight"] = 0.0
    dense["training"]["offset_weight"] = 0.0
    dense["training"]["balance_weight"] = 0.0
    arms = [
        {
            "name": "I0-native-A2",
            "family": "splot",
            "config_sha256": sha(i0),
            "precision": i0["training"]["precision"],
            "optimizer": i0["training"].get("optimizer", "adamw"),
            "objective": "native A2 loops2",
        },
        {
            "name": "dense-A0-matched",
            "family": "dense-ntp",
            "config_sha256": sha(dense),
            "precision": dense["training"]["precision"],
            "optimizer": dense["training"].get("optimizer", "adamw"),
            "objective": "dense A0 loops1",
        },
    ]
    study = {
        "schema": "splot-t0087-study-inputs-v1",
        "status": "frozen_not_authorized",
        "manifest_sha256": schedule["manifest_sha256"],
        "plan_sha256": schedule["plan_sha256"],
        "ordered_block_sha256": schedule["ordered_block_sha256"],
        "schedule_summary_sha256": sha(schedule),
        "schedule": {
            "content_tokens": schedule["content_tokens"],
            "ntp_labels": schedule["ntp_labels"],
            "a2_labels": schedule["a2_labels"],
            "content_bytes": schedule["content_bytes"],
            "blocks": schedule["blocks"],
            "batch_blocks": schedule["batch_blocks"],
            "accum_steps": schedule["accum_steps"],
            "updates": schedule["updates"],
            "cursors": {key: schedule[key] for key in (
                "cursor_0", "cursor_25m", "cursor_50m", "cursor_100m")},
        },
        "arms": arms,
        "shared": {
            "seed": i0["training"]["seed"],
            "tokenizer_sha256": "4a79f5410f5f1ec09f0ba8d119749f36e7d2b1e204dd3538fcd7fe9e3ba9b8bc",
            "same_ordered_schedule": True,
            "same_effective_tokens": True,
        },
        "evaluation_gates": [
            "independent held validation blocked from train families",
            "no sealed test read or scoring",
            "matched schedule/seed/accumulation for both arms",
            "finite model/optimizer state at every update",
            "device-specific memory and throughput qualification before launch",
        ],
        "launch_authorized": False,
        "review_required": True,
        "training_performed": False,
        "test_blocks_read": False,
    }
    write(args.out, study)
    if args.dense_config_out:
        write(args.dense_config_out, dense)
    print(json.dumps({"status": study["status"],
                      "schedule_summary_sha256": study["schedule_summary_sha256"],
                      "arms": [arm["name"] for arm in arms]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
