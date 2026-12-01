"""T0060 reconstructed full-arm wall measurement and indexed MAC parity."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0052_pretraining as t52
import t0056_pretraining as t56
import t0058_diagnostics as t58
import corpus_bridge_v4 as bridge
from experiment import seed_all


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def timed(fn):
    started = time.perf_counter()
    value = fn()
    return time.perf_counter() - started, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--run", action="append", required=True,
                        help="SEED=ARM=PATH")
    parser.add_argument("--mac-run", required=True, type=Path,
                        help="seed run root used for indexed MAC parity")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    dataset = bridge.V4Dataset.open(args.dataset_root, args.manifest_sha256)
    t56.set_reference_mode(False)
    t50.configure_cuda()
    results = {}
    for item in args.run:
        seed_text, arm, path = item.split("=", 2)
        seed = int(seed_text)
        run_root = Path(path)
        run = load_json(run_root / "run.json")
        config = run["config"]
        if arm == "dense" and config.get("model_family") != "dense-ntp":
            raise RuntimeError("dense arm config mismatch")
        if arm == "splot" and config.get("model_family") != "splot":
            raise RuntimeError("splot arm config mismatch")
        seed_all(seed)
        model, _, _, _, _ = t52.build(config, args.device)
        initial_eval_seconds, initial_eval = timed(
            lambda: t56.evaluate_real(model, dataset, config, device=args.device))
        if arm == "splot":
            initial_routing_seconds, _ = timed(
                lambda: t56.probe_routing(
                    model, [dataset.read_block(i) for i in run["probe_blocks"]],
                    config, args.device))
        else:
            initial_routing_seconds = 0.0
        del model
        torch.cuda.empty_cache()
        model = t58.load_splot(config, run_root / "checkpoint-final.pt",
                               args.device)
        final_eval_seconds, final_eval = timed(
            lambda: t56.evaluate_real(model, dataset, config, device=args.device))
        if arm == "splot":
            final_routing_seconds, _ = timed(
                lambda: t56.probe_routing(
                    model, [dataset.read_block(i) for i in run["probe_blocks"]],
                    config, args.device))
        else:
            final_routing_seconds = 0.0
        del model
        torch.cuda.empty_cache()
        state = torch.load(run_root / "checkpoint-final.pt", map_location="cpu",
                           weights_only=True)
        tmp = Path(args.out) / f"write-{seed}-{arm}.tmp"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        final_write_seconds = timed(
            lambda: t52.atomic_checkpoint(tmp, state))[0]
        if tmp.exists():
            tmp.unlink()
        reconstructed = (run["wall_seconds"] + initial_eval_seconds
                         + initial_routing_seconds + final_eval_seconds
                         + final_routing_seconds + final_write_seconds)
        results[f"{seed}-{arm}"] = {
            "seed": seed, "arm": arm,
            "training_loop_wall_seconds": run["wall_seconds"],
            "step_seconds_sum": run["step_seconds_sum"],
            "initial_validation_seconds": initial_eval_seconds,
            "initial_routing_seconds": initial_routing_seconds,
            "final_validation_seconds": final_eval_seconds,
            "final_routing_seconds": final_routing_seconds,
            "final_checkpoint_write_seconds": final_write_seconds,
            "reconstructed_full_wall_seconds": reconstructed,
            "reconstructed_full_wall_note": (
                "Original pre/post validation and final-checkpoint write were "
                "not instrumented by the frozen trainer; these components were "
                "re-measured from saved/rebuilt checkpoints after training."),
            "validation_initial_bpb": initial_eval["total"]["content_bpb"],
            "validation_final_bpb": final_eval["total"]["content_bpb"],
            "validation_bytes": final_eval["total"]["content_bytes"],
            "validation_labels": final_eval["total"]["content_labels"],
            "peak_cuda_allocated_bytes": run["peak_cuda_allocated_bytes"],
            "peak_cuda_reserved_bytes": run["peak_cuda_reserved_bytes"],
            "steps": run["steps"],
            "content_targets": run["unique_content_targets"],
            "ntp_labels": run["total_ntp_labels"],
            "checkpoint_writes_seconds": run["checkpoint_stats"]["write_seconds"],
        }
        print(json.dumps(results[f"{seed}-{arm}"], indent=2), flush=True)
    # Indexed ideal-MAC parity over the actual seed42 training order.
    mac_run = load_json(args.mac_run / "run.json")
    dense_run = load_json(args.mac_run.parent / "dense" / "run.json")
    splot_macs = 0
    dense_macs = 0
    segments = 0
    for row in mac_run["history"]:
        blocks = [dataset.read_block(block_id) for block_id in row["block_ids"]]
        splot_macs += t50.ideal_macs(mac_run["config"], blocks)["ideal_macs"]
        dense_macs += t50.ideal_macs(dense_run["config"], blocks)["ideal_macs"]
        segments += len(blocks)
    parity = {
        "seed": mac_run["config"]["training"]["seed"],
        "indexed_blocks": segments,
        "splot_ideal_macs": splot_macs,
        "dense_ideal_macs": dense_macs,
        "dense_splot_ratio": dense_macs / splot_macs,
        "relative_mismatch": abs(dense_macs / splot_macs - 1.0),
        "within_0_2_percent": abs(dense_macs / splot_macs - 1.0) <= 0.002,
        "order_sha256_splot": mac_run["order_sha256"],
        "order_sha256_dense": dense_run["order_sha256"],
        "paired_order_equal": mac_run["order_sha256"] == dense_run["order_sha256"],
        "accounting": "analytical ideal forward MACs, not measured FLOPs",
    }
    write_json(Path(args.out) / "full-wall.json",
               {"schema": "splot-t0060-cost-v1", "runs": results,
                "mac_parity": parity})
    print(json.dumps(parity, indent=2))


if __name__ == "__main__":
    main()
