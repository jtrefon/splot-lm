"""T0069 Linux panel adapter for corrected A0/A2 offset metrics.

Standard library only. The Linux evaluator may export per-block label arrays and
NLL/correctness rows; this adapter recomputes content-only bytes/BPB without
loading a model or raw text. Importing torch is deliberately unnecessary here.
"""
from __future__ import annotations

import json
from pathlib import Path

from t0069_byte_accounting import AccountingError, account_nll, aggregate


def recompute_panel_rows(rows, *, special_ids, eos_id=2):
    """Rows: block, nll_1/nll_2, optional correct_1/correct_2, optional depth."""
    if not isinstance(rows, list) or not rows:
        raise AccountingError("nonempty panel rows required")
    accounted = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or "block" not in row:
            raise AccountingError(f"row {index} missing block")
        block = row["block"]
        depth = row.get("depth", 1)
        if depth not in (1, 2):
            raise AccountingError("depth must be 1 or 2")
        item = {}
        for offset in (1, 2):
            nll_key = f"nll_{offset}"
            correct_key = f"correct_{offset}"
            if nll_key not in row:
                raise AccountingError(f"row {index} missing {nll_key}")
            result = account_nll(
                block, offset, row[nll_key], row.get(correct_key),
                special_ids=set(special_ids), eos_id=eos_id, strict=True)
            result["depth"] = depth
            result["domain"] = row.get("domain")
            result["language"] = row.get("language")
            item[offset] = result
        accounted.append(item)
    return aggregate(accounted)


def panel_summary(rows, *, special_ids, eos_id=2):
    result = recompute_panel_rows(rows, special_ids=special_ids, eos_id=eos_id)
    return {f"offset{offset}_depth{depth}": value
            for (offset, depth), value in result.items()}


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--special-ids", default="0,1,2,3,4,5,6,7")
    args = parser.parse_args(argv)
    data = json.loads(args.rows.read_text())
    special = {int(item) for item in args.special_ids.split(",") if item}
    result = panel_summary(data["rows"], special_ids=special,
                           eos_id=int(data.get("eos_id", 2)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "completed", "out": str(args.out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
