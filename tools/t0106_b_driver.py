#!/usr/bin/env python3
"""Run each T0106-B cell in a fresh process and aggregate."""
from __future__ import annotations
import json, os, re, resource, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) < 4:
    raise SystemExit("usage: t0106_b_driver.py WORK FAMILIES INPUTS")
TMP = Path(sys.argv[1]); FAMILIES = int(sys.argv[2]); INPUTS = sys.argv[3]
if not Path(INPUTS).is_file():
    raise SystemExit("explicit inputs locator missing")
def sanitize(text):
    text = re.sub(r"/Users/[^/\s]+", "<USER_HOME>", str(text))
    return re.sub(r"/private/[^/\s]+", "<PRIVATE>", text)
TMP.mkdir(parents=True, exist_ok=True)
rows, retrieval, runs = [], [], []
for ck in ("147m", "100m"):
    for ctx in (512, 1024):
        for lang in ("en", "pl"):
            for pos in range(FAMILIES):
                work = TMP / f"{ck}-{ctx}-{lang}-{pos}"
                work.mkdir(parents=True, exist_ok=True)
                started = time.time()
                proc = subprocess.run([
                    sys.executable, str(ROOT / "tools/t0106_b.py"),
                    "--inputs", INPUTS,
                    "--work", str(work), "--deadline", str(time.time() + 600),
                    "--families", "1", "--family-position", str(pos),
                    "--language", lang, "--contexts", str(ctx),
                    "--checkpoints", ck],
                    cwd=str(ROOT), capture_output=True, text=True,
                    env={**os.environ, "PYTHONPATH": "src:tools:tools/rep",
                         "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
                elapsed = time.time() - started
                record = {"checkpoint": ck, "context": ctx, "language": lang,
                          "position": pos, "returncode": proc.returncode,
                          "elapsed_s": elapsed,
                          "max_child_rss_bytes": int(
                              resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)}
                if proc.returncode != 0:
                    record["stderr"] = sanitize(proc.stderr[-500:])
                else:
                    bp = work / "b-bpb.json"
                    rt = work / "b-retrieval.json"
                    if bp.is_file():
                        rows.extend(json.loads(bp.read_text())["rows"])
                    if rt.is_file():
                        retrieval.extend(json.loads(rt.read_text())["rows"])
                runs.append(record)
                (TMP / "b-runs.json").write_text(json.dumps(runs, indent=2) + "\n")
                (TMP / "b-all-bpb.json").write_text(json.dumps(
                    {"schema": "splot-T0106-b-bpb-v1", "rows": rows}, indent=2) + "\n")
                (TMP / "b-all-retrieval.json").write_text(json.dumps(
                    {"schema": "splot-T0106-b-retrieval-v1", "rows": retrieval}, indent=2) + "\n")
print(json.dumps({"runs": len(runs), "rows": len(rows),
                  "retrieval": len(retrieval)}, indent=2))
