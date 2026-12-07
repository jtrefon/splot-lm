"""T0092 analytical sequence-indexed ideal-MAC accounting.

Counts the frozen plan's selected segment lengths, not measured FLOPs or
training speed.  For SPLOT it includes logical R2 readouts and native A2
offset heads; the dense comparator uses the T0060 dense GQA shape.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from accounting import DenseShape, Shape, account, dense_account
import t0092_common as common


def _parent_index(record_id, segment_index):
    match = re.search(r":s([0-9]{5,})$", str(record_id))
    if match:
        return str(record_id)[:match.start()], int(match.group(1))
    return str(record_id), int(segment_index)


def _shape(config):
    dense = config["dense"]
    return Shape(d=dense["width"], vocab=dense["vocab_size"],
                 q_heads=dense["q_heads"], kv_heads=dense["kv_heads"],
                 head=dense["head_dim"], gdn_heads=dense["q_heads"],
                 dense=dense["intermediate"],
                 expert=config["expert_intermediate"], experts=8, topk=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", required=True, type=Path)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--config-s", required=True, type=Path)
    parser.add_argument("--config-d", required=True, type=Path)
    parser.add_argument("--config-r", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plan = common.load(args.plan)
    root = args.stream
    parent_max = {}
    segment_meta = {}
    # Read train document pages directly; the format is the frozen v4 stream.
    manifest = common.load(root / "manifest.json")
    for page in manifest["document_pages"]:
        if page["split"] != "train":
            continue
        raw = (root / page["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != page["sha256"]:
            raise SystemExit("document page hash mismatch")
        for line in raw.splitlines():
            row = json.loads(line)
            segment_meta[row["segment_id"]] = row
            parent, index = _parent_index(row["record_id"],
                                          row.get("segment_index", 0))
            parent_max[parent] = max(parent_max.get(parent, -1), index)
    shapes = {
        "S": _shape(common.load_config(args.config_s)),
        "R": _shape(common.load_config(args.config_r)),
    }
    dense_config = common.load_config(args.config_d)["dense"]
    dense_shape = DenseShape(
        vocab=dense_config["vocab_size"], width=dense_config["width"],
        layers=dense_config["layers"], q_heads=dense_config["q_heads"],
        kv_heads=dense_config["kv_heads"], head=dense_config["head_dim"],
        dense=dense_config["intermediate"])
    lengths = []
    for block in plan["blocks"]:
        for segment in block["segments"]:
            take = int(segment["take_tokens"])
            meta = segment_meta.get(segment["segment_id"])
            if meta is None:
                raise SystemExit("segment metadata missing")
            parent, index = _parent_index(meta["record_id"],
                                          meta.get("segment_index", 0))
            final = index == parent_max.get(parent, -1)
            has_eos = (not bool(segment["truncated"])) and final
            lengths.append(take + 1 + int(has_eos))
    total = sum(lengths)
    result = {
        "schema": "splot-t0092-mac-accounting-v1",
        "plan_sha256": common.PLAN,
        "segments": len(lengths),
        "content_tokens": sum(int(segment["take_tokens"])
                              for block in plan["blocks"]
                              for segment in block["segments"]),
        "sum_segment_lengths": total,
        "length_digest": hashlib.sha256(
            common.canonical(lengths).encode("utf-8")).hexdigest(),
        "ideal_macs": {},
        "note": ("Analytical sequence-indexed ideal contraction counts; not "
                 "measured FLOPs, wall time or a speed claim."),
    }
    for arm, shape in shapes.items():
        per = account(shape, loops=2, context=1, readouts=2, offsets=2)
        values = [account(shape, loops=2, context=length, readouts=2,
                          offsets=2)["prefill_all_logits_macs"]
                  for length in lengths]
        result["ideal_macs"][arm] = {
            "physical": per["physical"] + (12_288 if arm == "R" else 0),
            "target_unique_active_min": per["target_unique_active_min"],
            "target_unique_active_max": per["target_unique_active_max"],
            "logical_blocks": per["logical_blocks"],
            "ideal_macs": sum(values),
            "mean_macs_per_segment": sum(values) / len(values),
            "a2_offsets": 2,
            "logical_readouts": 2,
        }
    values = [dense_account(dense_shape, context=length)["prefill_all_logits_macs"]
              for length in lengths]
    result["ideal_macs"]["D"] = {
        "physical": dense_shape.parameter_count() if hasattr(
            dense_shape, "parameter_count") else dense_account(
                dense_shape, context=1)["physical"],
        "ideal_macs": sum(values),
        "mean_macs_per_segment": sum(values) / len(values),
        "a2_offsets": 0,
        "logical_readouts": 1,
    }
    common.write(args.out, result)
    print(json.dumps(result["ideal_macs"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
