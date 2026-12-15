"""T0095 analytical parameter and ideal-MAC accounting (not measured FLOPs)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from accounting import Shape, account
import t0095_common as common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--content-tokens", type=int, required=True)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    config = common.load_config(args.config)
    dense = config["dense"]
    shape = Shape(d=dense["width"], vocab=dense["vocab_size"],
                  q_heads=dense["q_heads"], kv_heads=dense["kv_heads"],
                  head=dense["head_dim"], gdn_heads=dense["q_heads"],
                  dense=dense["intermediate"],
                  expert=config["expert_intermediate"], experts=8, topk=2)
    values = account(shape, loops=2, context=args.sequence_length,
                     readouts=2, mtp=True, offsets=2)
    report = {
        "schema": "splot-t0095-accounting-v1",
        "kind": "analytical ideal contraction MACs; not measured training FLOPs",
        "shape": dict(shape.__dict__),
        "loops": 2,
        "readouts": 2,
        "offset2_readouts": 2,
        "sequence_length": args.sequence_length,
        "physical_parameters": values["physical"],
        "active_parameter_target_min": values["target_unique_active_min"],
        "active_parameter_target_max": values["target_unique_active_max"],
        "physical_bytes_fp32": values["physical"] * 4,
        "ideal_decode_macs_per_token": values["decode_macs"],
        "ideal_prefill_macs_per_token": values["prefill_macs"],
        "content_tokens": args.content_tokens,
        "ideal_total_prefill_macs_at_content_tokens":
            values["prefill_macs"] * args.content_tokens,
        "measured_parameters": None,
        "note": "embedding lookups, norms, gates and scalar operations are "
                "excluded from contraction MACs; active range reflects top-k "
                "expert activation across passes, not semantic expert labels",
        "values": values,
    }
    common.write(Path(args.out), report)
    print(json.dumps({key: report[key] for key in (
        "physical_parameters", "active_parameter_target_min",
        "active_parameter_target_max", "ideal_decode_macs_per_token",
        "ideal_prefill_macs_per_token")}, indent=2))


if __name__ == "__main__":
    main()
