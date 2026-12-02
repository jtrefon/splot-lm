#!/usr/bin/env python3
"""CLI for the T0084 hardened paired-evidence auditor.

Exit codes:
  0  valid bundle, metrics computed
  2  invalid bundle (fail-closed schema/identity/denominator error)
  3  valid bundle with missing measured runs or incomplete inventory
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from t0084_evidence import (EvidenceError, audit_bundle, audit_error,
                            canonical_json, load_evidence, report_markdown)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True,
                        metavar="PATH",
                        help="JSONL/JSON evidence file or directory (repeatable)")
    parser.add_argument("--out", required=True, metavar="DIR",
                        help="directory for report.json and report.md")
    parser.add_argument("--expected-file-sha256", action="append", default=[],
                        metavar="NAME=SHA256",
                        help="optional exact input filename/hash pin")
    args = parser.parse_args(argv)
    expected = {}
    for item in args.expected_file_sha256:
        if "=" not in item:
            parser.error("--expected-file-sha256 requires NAME=SHA256")
        name, digest = item.split("=", 1)
        expected[name] = digest
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        bundle = load_evidence(args.input, expected_files=expected or None)
        report = audit_bundle(bundle)
        code = (0 if report["status"] == "valid"
                and bundle.inventory_status == "frozen_inventory" else 3)
    except EvidenceError as exc:
        report = audit_error(exc, args.input)
        code = 2
    (out / "report.json").write_text(canonical_json(report) + "\n",
                                     encoding="utf-8")
    (out / "report.md").write_text(report_markdown(report),
                                   encoding="utf-8")
    print(f"status={report['status']} report={out / 'report.json'} "
          f"markdown={out / 'report.md'}")
    if report.get("errors"):
        for error in report["errors"]:
            print(f"{error['code']}: {error['detail']}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
