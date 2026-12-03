"""Hash-preserve attempt-001 local artifacts without republishing content.

The script records SHA-256, byte size and a public-safe label for the original
attempt-001 evidence and the local-only corpus/checkpoint artifacts.  The
attempt-001 ``prompts.json`` is hashed only and explicitly quarantined because
it contains reversible held token arrays.  No private path is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import t0089_common as common

QUARANTINED = {"prompts.json", "panel.json"}


def hash_entry(label, path, *, local_only=True, quarantine=None):
    path = Path(path)
    return {
        "label": label,
        "bytes": path.stat().st_size,
        "sha256": common.sha256_file(path),
        "availability": "local-only; hash published" if local_only else "published",
        "quarantine": quarantine,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt1-evidence", required=True, type=Path)
    parser.add_argument("--scratch-root", required=True, type=Path)
    parser.add_argument("--t0082-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    result = {
        "schema": "splot-t0089-preservation-v1",
        "attempt1_source_commit": "f516aa7ba51eedea13e25823965133afc1982ff2",
        "attempt1_pr_head": "4e674409f9e1d1d90645b339ef41075a0986b547",
        "attempt1_pr": "https://github.com/jtrefon/splot-lm/pull/271",
        "attempt1_evidence": [],
        "local_artifacts": [],
        "quarantine": {
            "reversible_held_tokens": ["prompts.json"],
            "reason": ("Attempt-001 prompts.json contains reversible held dev "
                       "token sequences; hashed only, never copied to the clean "
                       "branch or evidence."),
            "panel_file_note": ("Attempt-001 panel.json is derived held-panel "
                                "metadata; hashed only."),
        },
        "test_blocks_read": False,
    }
    for path in sorted(args.attempt1_evidence.iterdir()):
        if not path.is_file():
            continue
        quarantine = None
        if path.name in QUARANTINED:
            quarantine = "reversible held token/panel metadata; hash only"
        result["attempt1_evidence"].append(
            hash_entry(f"attempt1/evidence/{path.name}", path,
                       quarantine=quarantine))

    selected = [
        ("corpus/manifest.json", args.scratch_root / "qat-corpus" / "manifest.json"),
        ("corpus/registry.json", args.scratch_root / "qat-corpus" / "registry.json"),
        ("corpus/token-bytes.json",
         args.scratch_root / "qat-corpus" / "token-bytes.json"),
        ("corpus/sealed/test-seal.json",
         args.scratch_root / "qat-corpus" / "sealed" / "test-seal.json"),
        ("corpus/tokens-train.bin",
         args.scratch_root / "qat-corpus" / "tokens-train-000.bin"),
        ("corpus/tokens-validation.bin",
         args.scratch_root / "qat-corpus" / "tokens-validation-000.bin"),
        ("w4/6m.bin", args.scratch_root / "w4-6m.bin"),
        ("w4/12m.bin", args.scratch_root / "w4-12000000.bin"),
        ("w4/24m.bin", args.scratch_root / "w4-final.bin"),
        ("supervisor/P.jsonl", args.scratch_root / "P.supervisor.jsonl"),
        ("supervisor/F.jsonl", args.scratch_root / "F.supervisor.jsonl"),
        ("supervisor/L.jsonl", args.scratch_root / "L.supervisor.jsonl"),
        ("rights/dgt-jrc.html",
         args.scratch_root / "rights" / "cd1f6ca5.html"),
        ("configs/config-P.json", args.scratch_root / "plan" / "config-P.json"),
        ("configs/config-F.json", args.scratch_root / "plan" / "config-F.json"),
        ("configs/config-L.json", args.scratch_root / "plan" / "config-L.json"),
        ("configs/plan-seed42.json",
         args.scratch_root / "plan" / "plan-seed42.json"),
    ]
    for arm in ("P", "F", "L"):
        for milestone in ("12000000", "24000000"):
            selected.append((
                f"arm/{arm}/checkpoint-{milestone}.pt",
                args.scratch_root / "arms" / arm / f"checkpoint-{milestone}.pt"))
        selected.append((f"arm/{arm}/run.json",
                         args.scratch_root / "arms" / arm / "run.json"))
        selected.append((f"arm/{arm}/history.jsonl",
                         args.scratch_root / "arms" / arm / "history.jsonl"))
    for label, name in (("6M", "checkpoint-6000000.pt"),
                        ("12M", "checkpoint-12000000.pt"),
                        ("24M", "checkpoint-final.pt")):
        selected.append((f"t0082/I0/{label}.pt",
                         args.t0082_root / "arms" / "I0" / name))
    selected.append(("t0082/I0/run.json",
                     args.t0082_root / "arms" / "I0" / "run.json"))
    for label, path in selected:
        if Path(path).is_file():
            result["local_artifacts"].append(hash_entry(label, path))
    result["local_corpus_inventory"] = {
        "document_files": len(list((args.scratch_root / "qat-corpus" /
                                    "documents").glob("*.jsonl"))),
        "block_files": len(list((args.scratch_root / "qat-corpus" /
                                 "blocks").glob("*.jsonl"))),
        "local_only": True,
        "note": "Page contents are covered by the frozen manifest page hashes.",
    }
    result["counts"] = {
        "attempt1_evidence_files": len(result["attempt1_evidence"]),
        "local_artifacts": len(result["local_artifacts"]),
    }
    common.write_json(args.out, result)
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
