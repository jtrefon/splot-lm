"""Emit the executable ordered schedule summary and cursor checkpoints."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import t0087_schedule5 as schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-blocks", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=4)
    args = parser.parse_args()
    ordered = schedule.OrderedSchedule(
        args.stream, args.manifest_sha256, args.plan,
        batch_blocks=args.batch_blocks, accum_steps=args.accum_steps)
    summary = ordered.summary()
    summary["schema"] = "splot-t0087-executable-schedule-v1"
    summary["training_performed"] = False
    summary["test_blocks_read"] = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
