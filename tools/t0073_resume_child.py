"""T0073 independent-process checkpoint resume child."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0052_pretraining as t52
import t0066_mtp_common as mtp
import t0073_common as common
import corpus_bridge_v4 as bridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--phase", choices=("continuous", "first", "second"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    config = common.strict_load(args.config)
    plan = common.strict_load(args.plan)["plan"]
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.5, torch.cuda.current_device())
    if args.phase == "second":
        if args.checkpoint is None:
            raise RuntimeError("second phase needs checkpoint")
        model, _, optimizer, _, objective = mtp.common.build(
            config, args.device, args.checkpoint)
        start = 2
    else:
        model, _, optimizer, _, objective = mtp.common.build(
            config, args.device, None)
        start = 0
    end = 4 if args.phase in ("continuous", "second") else 2
    for step in range(start, end):
        blocks = [dataset.read_block(i) for i in plan[step]["block_ids"]]
        inputs, labels = t52.collate(blocks, args.device)
        mtp.step(model, optimizer, mtp.objective, inputs, labels, "A2",
                 args.device)
    if args.phase == "first":
        t52.atomic_checkpoint(args.checkpoint, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "rng": mtp.common.snapshot_rng(args.device), "step": 2,
        })
    common.write_json(args.out, {
        "phase": args.phase, "steps": end,
        "digests": mtp.common.digests(model, optimizer, args.device),
    })


if __name__ == "__main__":
    main()
