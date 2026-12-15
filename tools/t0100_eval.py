#!/usr/bin/env python3
"""T0100 paired context and recurrent-depth evaluation on frozen T0099 weights.

The study scores the same held-out suffix of the same document under four
matched histories, at one and two recurrent passes, on the 100M and 147.2M
T0099 checkpoints.  A donor-history arm isolates genuine distant context from
mere input length.  Checkpoints are read-only; no training, optimizer restore
or weight publication occurs.

The command is a foreground supervisor.  It measures host headroom, spawns one
worker in its own process group, samples telemetry at most five seconds apart,
enforces the owner deadline and the footprint caps, then assembles immutable
REP evidence.  ``--worker`` and ``--assemble`` are internal modes used by the
supervisor and by evidence refresh; the public invocation is the one in the
reviewed task.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = "T0100"
ATTEMPT = 1
EVIDENCE = ROOT / "experiments/results/T0100/attempt-001"
T0099_EVIDENCE = ROOT / "experiments/results/T0099/attempt-001"
LN2 = math.log(2.0)
BOS = 1
IGNORE = -100
TARGET_START = 1920
TARGET_COUNT = 128
PANEL_TOKENS = 2048
MAX_FAMILIES = 32
MIN_FAMILIES = 8
SHAPES = ("A", "B", "C", "D")
SHAPE_HISTORY = {"A": 384, "B": 512, "C": 1920,
                 "D": 1408 + 512}  # donor prefix + the same last 512
SHAPE_INPUTS = {"A": 512, "B": 640, "C": 2048, "D": 2048}
CHECK_IDS = (
    "preservation", "identity", "exposure", "panel", "labels", "causality",
    "depth_parity", "nll_oracle", "paired_quality", "paired_cost",
    "uncertainty", "resource_safety", "privacy", "regression",
)
CAP_RSS = 5 * 1024**3
CAP_MPS = 3 * 1024**3
MIN_MEMORY_LEVEL = 30
MIN_DISK = 20 * 1000**3
MAX_SWAP_GROWTH = 512 * 1024**2
HEARTBEAT_TIMEOUT = 180.0
SAMPLE_INTERVAL = 5.0


class EvalError(RuntimeError):
    pass


class StopWork(RuntimeError):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------------------
# Small serialization helpers


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def utc(epoch=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ",
                         time.gmtime(time.time() if epoch is None else epoch))


def sanitize(text, *roots):
    text = str(text)
    for root in sorted({str(item) for item in roots if item},
                       key=len, reverse=True):
        text = text.replace(root, "<PRIVATE>")
    text = text.replace(str(Path.home()), "<HOME>")
    text = re.sub(r"/Users/[^/\s]+", "<USER_HOME>", text)
    return text


# ---------------------------------------------------------------------------
# Deadline and resource gates


def check_deadline(deadline, now=None):
    now = time.time() if now is None else float(now)
    remaining = float(deadline) - now
    if remaining <= 0:
        raise StopWork("deadline")
    return remaining


def memory_level():
    try:
        return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"],
                                  capture_output=True, text=True,
                                  check=True).stdout.strip())
    except Exception:
        return None


def swap_used_bytes():
    try:
        text = subprocess.run(["sysctl", "-n", "vm.swapusage"],
                              capture_output=True, text=True,
                              check=True).stdout
        match = re.search(r"used\s*=\s*([0-9.]+)([MG])", text)
        if not match:
            return None
        value = float(match.group(1))
        return int(value * (1024**2 if match.group(2) == "M" else 1024**3))
    except Exception:
        return None


def rss_bytes(path="/proc/self/statm"):
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except Exception:
        return None


def disk_free(path):
    try:
        return int(shutil.disk_usage(path).free)
    except Exception:
        return None


def child_rss(pid):
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                             capture_output=True, text=True, check=True).stdout
        return int(out.strip()) * 1024
    except Exception:
        return None


def resource_failure(sample):
    """Return a stop reason for an unsafe sample, else ``None``."""
    level = sample.get("memory_level")
    if level is None:
        return "missing_telemetry"
    if level < MIN_MEMORY_LEVEL:
        return "memory_headroom"
    rss = sample.get("child_rss_bytes")
    if rss is not None and rss > CAP_RSS:
        return "rss_cap"
    mps = sample.get("mps_driver_bytes")
    if mps is not None and mps > CAP_MPS:
        return "mps_cap"
    free = sample.get("disk_free_bytes")
    if free is not None and free < MIN_DISK:
        return "disk"
    swap = sample.get("swap_used_bytes")
    if swap is not None:
        baseline = sample.get("swap_baseline_bytes")
        if baseline is not None and swap > baseline + MAX_SWAP_GROWTH:
            return "swap_growth"
    return None


def sample_host(child=None, baseline_swap=None):
    return {
        "ts": time.time(),
        "utc": utc(),
        "memory_level": memory_level(),
        "swap_used_bytes": swap_used_bytes(),
        "swap_baseline_bytes": baseline_swap,
        "disk_free_bytes": disk_free(ROOT),
        "child_rss_bytes": child_rss(child) if child else None,
    }


# ---------------------------------------------------------------------------
# Input verification


INPUT_KEYS = ("checkpoint_100m", "checkpoint_147m", "token_root", "tokenizer",
              "corpus_manifest", "schedule")


def load_inputs(path):
    try:
        inputs = read_json(path)
    except (OSError, ValueError) as exc:
        raise EvalError("locator unreadable: " + type(exc).__name__) from exc
    missing = [key for key in INPUT_KEYS if not inputs.get(key)]
    if missing:
        raise EvalError("locator missing: " + ", ".join(missing))
    resolved = {}
    for key in INPUT_KEYS:
        item = Path(inputs[key]).expanduser()
        if not item.exists():
            raise EvalError(f"locator target missing: {key}")
        resolved[key] = item
    return resolved


def _checkpoint_pair(inputs, evidence):
    records = {
        "100m": evidence["milestone_100m"],
        "147m": evidence["final_checkpoint"],
    }
    result = {}
    for label, key in (("100m", "checkpoint_100m"), ("147m", "checkpoint_147m")):
        path = Path(inputs[key])
        record = records[label]
        actual_sha = sha_file(path)
        result[label] = {
            "path": path,
            "sha256": actual_sha,
            "bytes": path.stat().st_size,
            "expected_sha256": record["sha256"],
            "expected_bytes": record["bytes"],
            "match": (actual_sha == record["sha256"]
                      and path.stat().st_size == record["bytes"]),
            "record": record,
        }
    return result


def verify_identity(inputs, repo_root=ROOT):
    """Verify checkpoints, tokenizer, token shards and schedule before use."""
    import numpy as np
    import torch

    inputs = {key: Path(value) for key, value in inputs.items()}
    evidence = {
        "train": read_json(repo_root / "experiments/results/T0099/"
                           "attempt-001/train.json"),
        "tokens": read_json(repo_root / "experiments/results/T0099/"
                            "attempt-001/tokens.json"),
        "schedule": read_json(repo_root / "experiments/results/T0099/"
                              "attempt-001/schedule.json"),
        "corpus": read_json(repo_root / "experiments/results/T0099/"
                            "attempt-001/corpus.json"),
        "evaluation": read_json(repo_root / "experiments/results/T0099/"
                                "attempt-001/evaluation.json"),
    }
    pair = _checkpoint_pair(inputs, evidence["train"])
    if not all(item["match"] for item in pair.values()):
        raise EvalError("checkpoint SHA/size mismatch")

    tokenizer_sha = sha_file(inputs["tokenizer"])
    if tokenizer_sha != evidence["tokens"]["tokenizer_artifact_sha256"]:
        raise EvalError("tokenizer artifact SHA mismatch")
    manifest_sha = sha_file(inputs["corpus_manifest"])
    if manifest_sha != evidence["tokens"]["corpus_manifest_sha256"]:
        raise EvalError("corpus manifest SHA mismatch")

    index_path = Path(inputs["token_root"]) / "token-index.json"
    index = read_json(index_path)
    if index.get("schema") != "splot-T0099-token-index-v1":
        raise EvalError("unsupported token index schema")
    if int(index["tokens"]) != int(evidence["tokens"]["tokens"]):
        raise EvalError("token count mismatch")
    if int(index["bytes"]) != int(evidence["tokens"]["bytes"]):
        raise EvalError("byte count mismatch")
    shard_hashes = {}
    for name, key in (("tokens.u16", "tokens_u16_sha256"),
                      ("bytes.u8", "bytes_u8_sha256")):
        shard = Path(inputs["token_root"]) / name
        actual = sha_file(shard)
        if actual != index[key]:
            raise EvalError(f"token shard mismatch: {name}")
        shard_hashes[name] = actual
    if tokenizer_sha != index["tokenizer_artifact_sha256"]:
        raise EvalError("token index tokenizer mismatch")
    if manifest_sha != index["corpus_manifest_sha256"]:
        raise EvalError("token index corpus mismatch")

    schedule = read_json(inputs["schedule"])
    if schedule.get("plan_sha256") != evidence["schedule"]["plan_sha256"]:
        raise EvalError("schedule plan mismatch")
    stage = schedule["stages"][0]
    if (int(stage["stage_index"]) != 0 or int(stage["length"]) != 512
            or int(stage["seed"]) != 1512):
        raise EvalError("stage-0 schedule mismatch")

    # Model and checkpoint identities; no optimizer restore.
    from experiment import parameter_digest
    import t0099_train as tr

    checkpoints = {}
    for label, item in pair.items():
        state = torch.load(item["path"], map_location="cpu",
                           weights_only=True)
        if state.get("schema") != "splot-t0092-checkpoint-v1":
            raise EvalError(f"{label}: unsupported checkpoint schema")
        config = state.get("config")
        model_state = state.get("model")
        if not isinstance(config, dict) or not isinstance(model_state, dict):
            raise EvalError(f"{label}: checkpoint lacks config/model")
        if state.get("config_sha256") != hashlib.sha256(canonical(config)).hexdigest():
            raise EvalError(f"{label}: config digest mismatch")
        if (config["dense"]["vocab_size"] != 16384
                or config["recurrence"]["core"] != 4
                or config["recurrence"]["injection"] != "none"
                or config["training"]["mode"] != "A2"):
            raise EvalError(f"{label}: unexpected R2/A2/I0/V16k geometry")
        if int(state["stage_index"]) != 0:
            raise EvalError(f"{label}: not a stage-0 checkpoint")
        record = item["record"]
        if (int(state["cumulative_content_tokens"])
                != int(record["cumulative_content_tokens"])
                or int(state["update_index"]) != int(record["update_index"])
                or state.get("model_digest") != record["model_digest"]):
            raise EvalError(f"{label}: checkpoint metadata mismatch")
        cursor = state.get("cursor") or {}
        if (int(cursor.get("stage_index", -1)) != 0
                or int(cursor.get("consumed_content_tokens", -1))
                != int(state["cumulative_content_tokens"])
                or cursor.get("plan_sha256") != schedule["plan_sha256"]):
            raise EvalError(f"{label}: cursor mismatch")
        model, family, _ = tr.build_model(config, "cpu",
                                          activation_checkpointing=False)
        dtypes = {str(value.dtype) for value in model_state.values()}
        if dtypes != {"torch.float32"}:
            raise EvalError(f"{label}: non-FP32 tensors")
        model.load_state_dict(model_state, strict=True)
        model.eval()
        parameters = int(sum(p.numel() for p in model.parameters()))
        if parameters != 36_763_620 or family != "splot":
            raise EvalError(f"{label}: unexpected parameter count/family")
        if not all(bool(torch.isfinite(p).all())
                   for p in model.parameters()):
            raise EvalError(f"{label}: non-finite weights")
        recomputed = parameter_digest(model)
        if recomputed != state["model_digest"]:
            raise EvalError(f"{label}: parameter digest mismatch")
        checkpoints[label] = {
            "label": label,
            "sha256": item["sha256"],
            "bytes": item["bytes"],
            "model_digest": recomputed,
            "config_sha256": state["config_sha256"],
            "update_index": int(state["update_index"]),
            "cumulative_content_tokens": int(
                state["cumulative_content_tokens"]),
            "stage_index": int(state["stage_index"]),
            "stage": {"length": 512, "seed": 1512},
            "parameters": parameters,
            "family": family,
            "dtype": "float32",
            "finite": True,
            "cursor": {key: cursor.get(key) for key in
                       ("doc_position", "offset", "window_index",
                        "consumed_content_tokens", "cursor_sha256")},
            "model": model,
            "config": config,
        }
    identity = {
        "schema": "splot-T0100-identity-v1",
        "checkpoints": {label: {key: value for key, value in item.items()
                                if key not in ("model", "config")}
                        for label, item in checkpoints.items()},
        "tokenizer": {"sha256": tokenizer_sha,
                      "bytes": inputs["tokenizer"].stat().st_size},
        "token_index": {
            "sha256": sha_file(index_path),
            "tokens": int(index["tokens"]),
            "bytes": int(index["bytes"]),
            "documents": int(index["documents"]),
            "shards": shard_hashes,
        },
        "corpus_manifest": {"sha256": manifest_sha,
                            "bytes": inputs["corpus_manifest"].stat().st_size},
        "schedule": {"sha256": sha_file(inputs["schedule"]),
                     "plan_sha256": schedule["plan_sha256"],
                     "stage0": {"length": 512, "seed": 1512,
                                "target_content_tokens": 250_000_000}},
        "verified_utc": utc(),
    }
    identity["identity_sha256"] = digest(identity)
    return identity, checkpoints, index, schedule, evidence


# ---------------------------------------------------------------------------
# Exposure audit


def _bucket_add(target, key, value):
    target[key] = int(target.get(key, 0)) + int(value)


def replay_prefix(index, cutoff, start=0):
    """Replay stage-0 document order by lengths; no tokens are materialised."""
    import t0099_pack as pack

    order = pack.document_order(index, 1512, split="corpus")
    cutoff = int(cutoff)
    start = int(start)
    total = 0
    windows = 0
    composition = {"language": {}, "domain": {}, "source": {}}
    last = None
    for position, entry in enumerate(order):
        length = int(entry["tokens"])
        end = total + length
        overlap = max(0, min(end, cutoff) - max(total, start))
        if overlap:
            for key in ("language", "domain", "source"):
                _bucket_add(composition[key], entry[key], overlap)
            windows += (overlap + 511) // 512
            last = {"doc_position": position,
                    "doc_digest": hashlib.sha256(
                        ("T0100:doc:" + entry["doc_id"]).encode()).hexdigest(),
                    "offset": overlap if end > cutoff else 0,
                    "take": overlap}
        if total >= cutoff:
            break
        total = end
    return {
        "cutoff": cutoff,
        "start": start,
        "content_tokens": cutoff - start,
        "windows": windows,
        "document_position": last["doc_position"] if last else None,
        "offset": last["offset"] if last else None,
        "last_document": last,
        "composition": composition,
    }


def exposure_audit(inputs, index, evidence, work):
    train = evidence["train"]
    owner = train["owner_stop"]
    cursors = {
        "100m": {"content": 100_006_255, "update": 12_236,
                 "cursor": train["milestone_100m"]},
        "147m": {"content": 147_235_600, "update": 18_014,
                 "cursor": train["final_checkpoint"]},
    }
    prefixes = {}
    for label, item in cursors.items():
        replay = replay_prefix(index, item["content"])
        prefixes[label] = {
            **replay,
            "expected_document_position": None,
            "expected_offset": None,
            "window_index": replay["windows"],
            "windows_match": None,
        }
    # Read cursor positions from the checkpoint sidecars through the published
    # train.json identity (final and milestone entries carry no cursor).
    for label, name in (("100m", "t0099-0100006255-milestone-100000000.json"),
                        ("147m", "t0099-0147235600-final.json")):
        sidecar = Path(inputs["checkpoint_147m"]).parent / name
        if sidecar.is_file():
            record = read_json(sidecar)
            cursor = record.get("cursor", {})
            prefixes[label]["expected_document_position"] = \
                cursor.get("doc_position")
            prefixes[label]["expected_offset"] = cursor.get("offset")
            prefixes[label]["expected_window_index"] = \
                cursor.get("window_index")
            prefixes[label]["windows_match"] = (
                int(prefixes[label]["windows"])
                == int(cursor.get("window_index", -1)))
            prefixes[label]["cursor_match"] = (
                prefixes[label]["document_position"]
                == cursor.get("doc_position")
                and prefixes[label]["offset"] == cursor.get("offset")
                and prefixes[label]["content_tokens"]
                == cursor.get("consumed_content_tokens"))
    interval = replay_prefix(index, cursors["147m"]["content"],
                             start=cursors["100m"]["content"])
    last5m = {
        label: replay_prefix(index, item["content"],
                             start=item["content"] - 5_000_000)
        for label, item in cursors.items()
    }
    # Observed rows; recovery repeats the same cursor after a clean restart.
    observed_rows = []
    for candidate in (Path(inputs["checkpoint_147m"]).parent.parent
                      / "metrics.jsonl",
                      ROOT / "experiments/results/T0099/attempt-001/"
                      "metrics.jsonl"):
        if candidate.is_file():
            observed_rows = read_jsonl(candidate)
            break
    by_cursor = {}
    for row in observed_rows:
        by_cursor[row.get("cursor_sha256")] = row
    unique = sorted(by_cursor.values(),
                    key=lambda row: int(row.get("cumulative_content_tokens", 0)))
    observed = {
        "rows_total": len(observed_rows),
        "rows_unique": len(unique),
        "duplicate_recovery_rows": len(observed_rows) - len(unique),
        "first_cumulative": unique[0]["cumulative_content_tokens"]
        if unique else None,
        "last_cumulative": unique[-1]["cumulative_content_tokens"]
        if unique else None,
        "last_update": unique[-1].get("update") if unique else None,
        "last_5m_content_tokens": sum(
            int(row.get("content_tokens", 0)) for row in unique
            if int(row.get("cumulative_content_tokens", 0))
            > cursors["147m"]["content"] - 5_000_000),
        "planned_last_5m": last5m["147m"]["content_tokens"],
        "matches_final_cursor": bool(
            unique and int(unique[-1]["cumulative_content_tokens"])
            == cursors["147m"]["content"]),
    }
    # Cell deltas recomputed from the published T0099 NLL/bytes.
    cells = {}
    total_bytes = {label: 0 for label in ("100m", "147m")}
    for label in ("100m", "147m"):
        for length, lane in evidence["evaluation"]["results"][label][
                "lengths"].items():
            total_bytes[label] += int(lane["ntp_bytes"])
    for length in ("512", "1024", "2048"):
        for cell_key in sorted(evidence["evaluation"]["results"]["100m"][
                "lengths"][length]["by_cell"]):
            a = evidence["evaluation"]["results"]["100m"]["lengths"][length][
                "by_cell"][cell_key]
            b = evidence["evaluation"]["results"]["147m"]["lengths"][length][
                "by_cell"][cell_key]
            delta_nll = float(b["ntp_nll"]) - float(a["ntp_nll"])
            delta_bpb = delta_nll / (LN2 * int(b["ntp_bytes"]))
            cells[f"{length}:{cell_key}"] = {
                "length": int(length),
                "language": cell_key.split(":")[0],
                "domain": cell_key.split(":")[1],
                "ntp_bytes_100m": int(a["ntp_bytes"]),
                "ntp_bytes_147m": int(b["ntp_bytes"]),
                "ntp_bpb_100m": float(a["ntp_bpb"]),
                "ntp_bpb_147m": float(b["ntp_bpb"]),
                "delta_bpb": delta_bpb,
                "contribution_bpb": delta_nll / (LN2 * total_bytes["147m"]),
            }
    # Dev family disjointness.
    corpus_families = {entry["family"] for entry in index["entries"]
                       if entry["split"] == "corpus"}
    dev_families = {entry["family"] for entry in index["entries"]
                    if entry["split"] == "dev"}
    report = {
        "schema": "splot-T0100-exposure-v1",
        "method": "independent length replay of stage-0 seed 1512; planned "
                  "reconstruction, not observed token logits",
        "prefixes": prefixes,
        "interval_100m_to_147m": interval,
        "last_5m": last5m,
        "observed": observed,
        "dev_family_overlap": sorted(corpus_families & dev_families),
        "no_dev_in_stream": not (corpus_families & dev_families),
        "t0099_cell_deltas": cells,
        "total_ntp_bytes": total_bytes,
        "created_utc": utc(),
    }
    report["exposure_sha256"] = digest(report)
    return report


# ---------------------------------------------------------------------------
# Panel freeze


def _doc_digest(doc_id):
    return hashlib.sha256(("T0100:doc:" + doc_id).encode()).hexdigest()


def _family_digest(family):
    return hashlib.sha256(("T0100:family:" + family).encode()).hexdigest()


def freeze_panel(index, store, max_families=MAX_FAMILIES):
    """Freeze one prose family per language before any logits are computed."""
    import numpy as np

    stratified = {}
    for language in ("en", "pl"):
        candidates = [entry for entry in index["entries"]
                      if entry["split"] == "dev"
                      and entry["language"] == language
                      and entry["domain"] == "prose"
                      and int(entry["tokens"]) >= PANEL_TOKENS]
        candidates.sort(key=lambda entry: hashlib.sha256(
            ("T0100:42:" + entry["doc_id"]).encode()).hexdigest())
        selected, seen = [], set()
        for entry in candidates:
            if entry["family"] in seen:
                continue
            selected.append(entry)
            seen.add(entry["family"])
            if len(selected) >= max_families:
                break
        stratified[language] = selected
    # A stratum with fewer than two independent families cannot donate.
    for language in list(stratified):
        if len(stratified[language]) < 2:
            stratified[language] = []
    selected_any = sum(len(items) for items in stratified.values())
    panel = []
    order = []
    for language in ("en", "pl"):
        items = stratified[language]
        for position, entry in enumerate(items):
            donor = items[(position + 1) % len(items)]
            if donor["family"] == entry["family"]:
                raise EvalError("donor family equals recipient family")
            tokens = np.asarray(store.doc_tokens(entry["doc_id"]),
                                dtype=np.uint16)
            byte_lengths = np.asarray(store.doc_bytes(entry["doc_id"]),
                                      dtype=np.uint8)
            donor_tokens = np.asarray(store.doc_tokens(donor["doc_id"]),
                                      dtype=np.uint16)
            if len(tokens) < PANEL_TOKENS or len(donor_tokens) < PANEL_TOKENS:
                raise EvalError("panel document shorter than 2048 tokens")
            target = tokens[TARGET_START:TARGET_START + TARGET_COUNT]
            target_bytes = byte_lengths[TARGET_START:TARGET_START
                                        + TARGET_COUNT]
            record = {
                "panel_id": digest({
                    "language": language,
                    "family_digest": _family_digest(entry["family"]),
                    "doc_digest": _doc_digest(entry["doc_id"]),
                }),
                "language": language,
                "domain": "prose",
                "stratum": f"{language}:prose",
                "family_digest": _family_digest(entry["family"]),
                "doc_digest": _doc_digest(entry["doc_id"]),
                "donor_family_digest": _family_digest(donor["family"]),
                "donor_doc_digest": _doc_digest(donor["doc_id"]),
                "token_positions": [TARGET_START,
                                    TARGET_START + TARGET_COUNT - 1],
                "panel_tokens": PANEL_TOKENS,
                "byte_span": int(byte_lengths[:PANEL_TOKENS].sum()),
                "target_byte_span": int(target_bytes.sum()),
                "target_byte_min": int(target_bytes.min()),
                "target_byte_max": int(target_bytes.max()),
                "label_sha256": hashlib.sha256(
                    target.astype("<u2").tobytes()).hexdigest(),
                "denominator_sha256": hashlib.sha256(
                    target_bytes.tobytes()).hexdigest(),
            }
            panel.append(record)
            order.append({"language": language,
                          "family_digest": record["family_digest"],
                          "panel_id": record["panel_id"]})
    # Execution order: final checkpoint first, alternating languages.
    execution = []
    for checkpoint in ("147m", "100m"):
        # Build from the frozen per-language sequences in panel order.
        per_language = {language: [item for item in panel
                                   if item["language"] == language]
                        for language in ("en", "pl")}
        for position in range(max((len(per_language[language])
                                   for language in ("en", "pl")), default=0)):
            for language in ("en", "pl"):
                if position < len(per_language[language]):
                    example = per_language[language][position]
                    for shape in SHAPES:
                        execution.append({
                            "checkpoint": checkpoint,
                            "language": language,
                            "panel_id": example["panel_id"],
                            "shape": shape,
                        })
    families = {language: len(stratified[language])
                for language in ("en", "pl")}
    frozen = {
        "schema": "splot-T0100-panel-v1",
        "seed": 42,
        "selection": "SHA-256('T0100:42:'+doc_id) order, first independent "
                     "family per language; first 2048 tokens; donor is the "
                     "next frozen family in the same stratum, cyclic",
        "families": families,
        "panel_count": len(panel),
        "descriptive_only": any(count < MIN_FAMILIES
                                for count in families.values()),
        "records": panel,
        "execution_order": execution,
        "frozen_utc": utc(),
    }
    frozen["panel_sha256"] = digest(frozen)
    return frozen, stratified


def build_example(store, entry, shape, donor_entry):
    """Build one exact BOS+history+127-target input; returns numpy arrays."""
    import numpy as np

    if shape not in SHAPE_HISTORY:
        raise EvalError("unknown shape")
    tokens = np.asarray(store.doc_tokens(entry["doc_id"]), dtype=np.uint16)
    byte_lengths = np.asarray(store.doc_bytes(entry["doc_id"]), dtype=np.uint8)
    if len(tokens) < PANEL_TOKENS:
        raise EvalError("document shorter than panel")
    target = tokens[TARGET_START:TARGET_START + TARGET_COUNT].astype(np.int64)
    target_bytes = byte_lengths[TARGET_START:TARGET_START
                                + TARGET_COUNT].astype(np.int64)
    if shape == "D":
        donor = np.asarray(store.doc_tokens(donor_entry["doc_id"]),
                           dtype=np.uint16)
        if len(donor) < 1408:
            raise EvalError("donor shorter than 1408 tokens")
        history = np.concatenate([donor[:1408].astype(np.int64),
                                  tokens[1408:1920].astype(np.int64)])
    elif shape == "A":
        history = tokens[1536:1920].astype(np.int64)
    elif shape == "B":
        history = tokens[1408:1920].astype(np.int64)
    else:
        history = tokens[0:1920].astype(np.int64)
    input_ids = np.concatenate([np.asarray([BOS], dtype=np.int64), history,
                                target[:TARGET_COUNT - 1]])
    expected = SHAPE_INPUTS[shape]
    if len(input_ids) != expected:
        raise EvalError(f"shape {shape}: input length {len(input_ids)} "
                        f"!= {expected}")
    if not np.array_equal(input_ids[-127:], target[:127]):
        raise EvalError("target prefix mismatch")
    # The final target is predicted from the final input position and is never
    # appended to the input.  A repeated earlier occurrence is legitimate.
    if int(input_ids[0]) != BOS:
        raise EvalError("missing BOS")
    return {
        "shape": shape,
        "language": entry["language"],
        "doc_digest": _doc_digest(entry["doc_id"]),
        "donor_doc_digest": _doc_digest(donor_entry["doc_id"]),
        "input_ids": input_ids,
        "target": target,
        "target_bytes": target_bytes,
        "position_ids": np.arange(len(input_ids), dtype=np.int64),
        "document_ids": np.ones(len(input_ids), dtype=np.int64),
        "valid": np.ones(len(input_ids), dtype=bool),
        "label_sha256": hashlib.sha256(
            target.astype("<u2").tobytes()).hexdigest(),
        "denominator_sha256": hashlib.sha256(
            target_bytes.astype("<u1").tobytes()).hexdigest(),
    }


def example_tensors(example, device):
    import torch
    ids = torch.from_numpy(example["input_ids"]).to(device)[None, :]
    docs = torch.from_numpy(example["document_ids"]).to(device)[None, :]
    positions = torch.from_numpy(example["position_ids"]).to(device)[None, :]
    valid = torch.from_numpy(example["valid"]).to(device)[None, :]
    labels = torch.from_numpy(example["target"]).to(device)[None, :]
    return ids, docs, positions, valid, labels


# ---------------------------------------------------------------------------
# Scoring and checks


def nll_float64(logits, labels):
    """Independent float64 logsumexp on CPU (MPS has no float64 kernel)."""
    import torch
    values = logits.detach().to("cpu").to(torch.float64)
    chosen = values.gather(-1, labels.long().to("cpu").unsqueeze(-1)
                           ).squeeze(-1)
    nll = torch.logsumexp(values, dim=-1) - chosen
    return nll


def nll_float32(logits, labels):
    """PyTorch cross-entropy reference on float64-upcast model logits.

    The model emits FP32; the cross-check isolates the independent logsumexp
    formula from FP32 accumulation noise by running both sides in float64.
    """
    import torch
    import torch.nn.functional as functional
    values = logits.detach().to("cpu").to(torch.float64)
    return functional.cross_entropy(
        values.reshape(-1, values.shape[-1]),
        labels.long().to("cpu").reshape(-1), reduction="none")


def last_readout(logits, count=TARGET_COUNT):
    if logits.shape[1] < count:
        raise EvalError("readout shorter than target count")
    return logits[:, -count:, :]


def scored_logits(output, lane):
    if lane not in output.logits:
        raise EvalError("missing readout")
    return last_readout(output.logits[lane])


def joint_forward(model, tensors):
    import torch
    ids, docs, positions, valid, _ = tensors
    with torch.no_grad():
        return model(ids, docs, positions, valid, loops=2,
                     readouts=(1, 2), offset2_depths=())


def standalone_forward(model, tensors, loops):
    import torch
    ids, docs, positions, valid, _ = tensors
    with torch.no_grad():
        return model(ids, docs, positions, valid, loops=loops,
                     readouts=(loops,), offset2_depths=())


def device_memory():
    import torch
    if torch.backends.mps.is_available() and torch.device("mps").type == "mps":
        try:
            return {"mps_current_bytes": int(torch.mps.current_allocated_memory()),
                    "mps_driver_bytes": int(torch.mps.driver_allocated_memory())}
        except Exception:
            pass
    return {"mps_current_bytes": None, "mps_driver_bytes": None}


def parity_check(model, example, device):
    """Compare joint R1/R2 with separate one-pass/final-only calls."""
    import torch
    tensors = example_tensors(example, device)
    joint = joint_forward(model, tensors)
    one = standalone_forward(model, tensors, 1)
    final = standalone_forward(model, tensors, 2)
    diffs = {}
    for lane, separate in ((1, one), (2, final)):
        left = scored_logits(joint, lane).detach().to("cpu").to(torch.float64)
        right = scored_logits(separate, lane).detach().to("cpu").to(torch.float64)
        diffs[str(lane)] = float((left - right).abs().max().item())
    return {
        "check": "depth_parity",
        "shape": example["shape"],
        "language": example["language"],
        "max_abs_logit_diff": diffs,
        "tolerance": 1e-5,
        "pass": all(value <= 1e-5 for value in diffs.values()),
    }


def causality_check(model, example, device, cut=None):
    """Perturb future input tokens and compare logits strictly before the cut."""
    import torch
    import numpy as np
    ids, docs, positions, valid, labels = example_tensors(example, device)
    length = ids.shape[1]
    cut = length - 64 if cut is None else int(cut)
    if not 1 < cut < length:
        raise EvalError("invalid causality cut")
    before = joint_forward(model, (ids, docs, positions, valid, labels))
    perturbed_ids = ids.clone()
    tail = perturbed_ids[:, cut:]
    perturbed_ids[:, cut:] = torch.where(tail >= 16000,
                                         tail - 1000, tail + 1000)
    after = joint_forward(model, (perturbed_ids, docs, positions, valid,
                                  labels))
    diffs = {}
    for lane in (1, 2):
        left = before.logits[lane][:, :cut, :].detach().to("cpu").to(torch.float64)
        right = after.logits[lane][:, :cut, :].detach().to("cpu").to(torch.float64)
        diffs[str(lane)] = float((left - right).abs().max().item())
    return {
        "check": "causality",
        "shape": example["shape"],
        "language": example["language"],
        "cut": cut,
        "perturbed_positions": length - cut,
        "max_abs_logit_diff": diffs,
        "tolerance": 1e-5,
        "pass": all(value <= 1e-5 for value in diffs.values()),
    }


def nll_oracle_check(model, example, device, indices=16):
    """Compare float32 cross-entropy with an independent float64 logsumexp."""
    import torch
    tensors = example_tensors(example, device)
    labels = tensors[4]
    output = joint_forward(model, tensors)
    report = {}
    worst = 0.0
    pick = list(range(0, TARGET_COUNT, max(1, TARGET_COUNT // indices)))[
        :indices]
    for lane in (1, 2):
        logits = scored_logits(output, lane)
        if logits.shape[1] != labels.shape[1]:
            raise EvalError("label/logit length mismatch")
        fast = nll_float32(logits, labels).reshape(-1)[pick]
        slow = nll_float64(logits, labels).reshape(-1)[pick]
        delta = float((fast - slow).abs().max().item())
        worst = max(worst, delta)
        report[str(lane)] = {"picked": len(pick), "max_abs_nll_delta": delta}
    return {
        "check": "nll_oracle",
        "shape": example["shape"],
        "language": example["language"],
        "predictions_per_lane": 16,
        "lanes": report,
        "max_abs_nll_delta": worst,
        "tolerance": 1e-5,
        "pass": worst <= 1e-5,
    }


def score_example(model, example, device):
    import torch
    tensors = example_tensors(example, device)
    started = time.time()
    output = joint_forward(model, tensors)
    if device == "mps":
        torch.mps.synchronize()
    elapsed = time.time() - started
    labels = tensors[4]
    rows = {}
    for lane in (1, 2):
        logits = scored_logits(output, lane)
        if logits.shape[1] != labels.shape[1]:
            raise EvalError("label/logit length mismatch")
        if not bool(torch.isfinite(logits).all()):
            raise EvalError("non-finite logits")
        nll = nll_float64(logits, labels)
        rows[str(lane)] = {
            "nll_sum": float(nll.sum().item()),
            "nll": [round(float(value), 8)
                    for value in nll.reshape(-1).tolist()],
        }
    return {
        "shape": example["shape"],
        "language": example["language"],
        "doc_digest": example["doc_digest"],
        "donor_doc_digest": example["donor_doc_digest"],
        "input_positions": int(example["input_ids"].shape[0]),
        "target_tokens": TARGET_COUNT,
        "target_bytes": int(example["target_bytes"].sum()),
        "label_sha256": example["label_sha256"],
        "denominator_sha256": example["denominator_sha256"],
        "lanes": rows,
        "seconds": elapsed,
        "device_memory": device_memory(),
        "rss_bytes": rss_bytes(),
        "finite": True,
        "labels_exact": True,
    }


# ---------------------------------------------------------------------------
# Paired analysis


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = int(fraction * (len(ordered) - 1))
    return ordered[position]


def bootstrap_paired(families, reps=10000, seed=42):
    """Paired whole-family bootstrap of pooled NLL/byte ratios."""
    if not families:
        raise EvalError("empty bootstrap")
    lengths = {len(item["delta"]) for item in families}
    if len(lengths) != 1:
        raise EvalError("ragged family lanes")
    count = lengths.pop()
    if count < 1:
        raise EvalError("empty family lane")
    rng = random.Random(seed)
    point = (sum(sum(item["delta"]) for item in families)
             / (LN2 * sum(item["bytes"] for item in families)))
    values = []
    for _ in range(reps):
        picked = [families[rng.randrange(len(families))]
                  for _ in range(len(families))]
        numerator = sum(sum(item["delta"]) for item in picked)
        denominator = LN2 * sum(item["bytes"] for item in picked)
        values.append(numerator / denominator)
    return {
        "reps": reps,
        "seed": seed,
        "families": len(families),
        "point": point,
        "low": _percentile(values, 0.025),
        "high": _percentile(values, 0.975),
        "median": _percentile(values, 0.5),
    }


def contrast(rows_by_family, language, shape_a, shape_b, lane_a, lane_b):
    families = []
    for key in sorted(rows_by_family):
        language_key, position = key
        if language_key != language:
            continue
        a = rows_by_family[key].get((shape_a, lane_a))
        b = rows_by_family[key].get((shape_b, lane_b))
        if a is None or b is None:
            continue
        families.append({"delta": [a - b], "bytes": rows_by_family[key][
            ("bytes", 0)]})
    if not families:
        return None
    return bootstrap_paired(families)


def bootstrap_pooled(per_language, reps=10000, seed=42):
    """Pool languages, resampling whole families independently per language."""
    rng = random.Random(seed)
    languages = [name for name in ("en", "pl") if per_language.get(name)]
    if not languages:
        raise EvalError("no pooled languages")
    point = (sum(sum(item["delta"]) for name in languages
                 for item in per_language[name])
             / (LN2 * sum(item["bytes"] for name in languages
                          for item in per_language[name])))
    values = []
    for _ in range(reps):
        numerator = 0.0
        denominator = 0.0
        for name in languages:
            families = per_language[name]
            for _ in range(len(families)):
                item = families[rng.randrange(len(families))]
                numerator += sum(item["delta"])
                denominator += item["bytes"]
        values.append(numerator / (LN2 * denominator))
    return {
        "reps": reps,
        "seed": seed,
        "families": sum(len(per_language[name]) for name in languages),
        "point": point,
        "low": _percentile(values, 0.025),
        "high": _percentile(values, 0.975),
        "median": _percentile(values, 0.5),
    }


def build_paired_analysis(evaluation):
    """Compute per-language and pooled paired contrasts for both checkpoints."""
    rows = evaluation.get("rows", [])
    if not rows:
        return {"schema": "splot-T0100-analysis-v1", "status": "incomplete"}
    grouped = {}
    for row in rows:
        key = (row["language"], row["panel_id"])
        grouped.setdefault(row["checkpoint"], {}).setdefault(key, {})[
            (row["shape"], 1)] = row["lanes"]["1"]["nll_sum"]
        grouped[row["checkpoint"]][key][(row["shape"], 2)] = \
            row["lanes"]["2"]["nll_sum"]
        grouped[row["checkpoint"]][key][("bytes", 0)] = row["target_bytes"]
    complete_map = {}
    for checkpoint, families in grouped.items():
        complete_map[checkpoint] = bool(
            evaluation.get("complete")
            and all({shape for shape in SHAPES} <=
                    {shape for (shape, _lane) in values
                     if isinstance(shape, str)}
                    for values in families.values()))
    analysis = {
        "schema": "splot-T0100-analysis-v1",
        "checkpoint_rows": {key: len(value)
                            for key, value in grouped.items()},
        "complete_panel": complete_map,
        "contrasts": {},
        "languages": ["en", "pl"],
        "note": "Intervals are conditional on the frozen donor mapping and "
                "approximate because donor families recur as recipients. "
                "One seed, development diagnostic, no mechanism claim.",
    }
    definitions = {
        "depth_R2_minus_R1_A": ("A", 2, "A", 1),
        "context_C_minus_B_R2": ("C", 2, "B", 2),
        "specificity_C_minus_D_R2": ("C", 2, "D", 2),
        "distractor_D_minus_B_R2": ("D", 2, "B", 2),
    }
    for checkpoint, families in grouped.items():
        if not complete_map.get(checkpoint):
            analysis["contrasts"][checkpoint] = {
                "status": "incomplete", "items": {}}
            continue
        items = {}
        for name, (shape_a, lane_a, shape_b, lane_b) in definitions.items():
            per_language_raw = {}
            for language in ("en", "pl"):
                lane = []
                for key in sorted(families):
                    if key[0] != language:
                        continue
                    a = families[key].get((shape_a, lane_a))
                    b = families[key].get((shape_b, lane_b))
                    if a is None or b is None:
                        continue
                    lane.append({"delta": [a - b],
                                 "bytes": families[key][("bytes", 0)]})
                if lane:
                    per_language_raw[language] = lane
            per_language = {
                language: bootstrap_paired(lane)
                for language, lane in per_language_raw.items()}
            items[name] = {
                "per_language": per_language,
                "pooled": bootstrap_pooled(per_language_raw)
                if per_language_raw else None,
                "language_signs": {
                    language: (value["point"] < 0 if value else None)
                    for language, value in per_language.items()},
            }
        analysis["contrasts"][checkpoint] = {"status": "complete",
                                             "items": items}
    final = analysis["contrasts"].get("147m", {})
    if final.get("status") != "complete":
        analysis["recommendation"] = {
            "depth_follow_up": None, "context_follow_up": None,
            "classification": "incomplete"}
    else:
        depth = final["items"]["depth_R2_minus_R1_A"]["pooled"]
        context = final["items"]["context_C_minus_B_R2"]["pooled"]
        specific = final["items"]["specificity_C_minus_D_R2"]["pooled"]
        depth_ok = bool(depth and depth["high"] < 0
                        and all(final["items"]["depth_R2_minus_R1_A"][
                            "language_signs"].values()))
        context_ok = bool(context and specific
                          and context["high"] < 0 and specific["high"] < 0
                          and all(final["items"]["context_C_minus_B_R2"][
                              "language_signs"].values())
                          and all(final["items"]["specificity_C_minus_D_R2"][
                              "language_signs"].values()))
        analysis["recommendation"] = {
            "depth_follow_up": depth_ok,
            "context_follow_up": context_ok,
            "classification": ("positive" if depth_ok or context_ok
                               else "uncertain_or_adverse"),
            "rule": "depth requires upper bound below zero and both language "
                    "estimates improving; context requires both C-B and C-D "
                    "upper bounds below zero and both language signs for each",
        }
    analysis["analysis_sha256"] = digest(analysis)
    return analysis


# ---------------------------------------------------------------------------
# Cost timing


def paired_cost(model, examples, device, reps=5, deadline=None):
    """Standalone one- and two-pass timing on matched inputs."""
    import torch
    results = []
    for language, example in examples:
        for shape in ("A", "C"):
            selected = example[shape]
            tensors = example_tensors(selected, device)
            for loops in (1, 2):
                standalone_forward(model, tensors, loops)  # warmup
            if device == "mps":
                torch.mps.synchronize()
            pairs = []
            order = [(1, 2), (2, 1)] * 3
            for pair_index in range(reps):
                first, second = order[pair_index % len(order)]
                durations = {}
                memories = {}
                for loops in (first, second):
                    if deadline is not None:
                        check_deadline(deadline)
                    if device == "mps":
                        torch.mps.synchronize()
                    started = time.perf_counter()
                    standalone_forward(model, tensors, loops)
                    if device == "mps":
                        torch.mps.synchronize()
                    durations[loops] = time.perf_counter() - started
                    memories[loops] = device_memory()
                pairs.append({"loops1_s": durations[1],
                              "loops2_s": durations[2],
                              "memory1": memories[1],
                              "memory2": memories[2]})
            median = lambda values: sorted(values)[len(values) // 2]
            l1 = median([row["loops1_s"] for row in pairs])
            l2 = median([row["loops2_s"] for row in pairs])
            ratio = median([row["loops2_s"] / row["loops1_s"]
                            for row in pairs])
            peak_driver = max((row[key].get("mps_driver_bytes") or 0)
                              for row in pairs for key in ("memory1",
                                                           "memory2"))
            results.append({
                "language": language,
                "shape": shape,
                "input_positions": int(selected["input_ids"].shape[0]),
                "target_bytes": int(selected["target_bytes"].sum()),
                "repetitions": len(pairs),
                "loops1_median_s": l1,
                "loops2_median_s": l2,
                "loops2_over_loops1": ratio,
                "loops1_spread_s": [min(row["loops1_s"] for row in pairs),
                                    max(row["loops1_s"] for row in pairs)],
                "loops2_spread_s": [min(row["loops2_s"] for row in pairs),
                                    max(row["loops2_s"] for row in pairs)],
                "loops1_positions_per_s": selected["input_ids"].shape[0] / l1,
                "loops2_positions_per_s": selected["input_ids"].shape[0] / l2,
                "loops1_scored_bytes_per_s": int(
                    selected["target_bytes"].sum()) / l1,
                "loops2_scored_bytes_per_s": int(
                    selected["target_bytes"].sum()) / l2,
                "peak_mps_driver_bytes": peak_driver or None,
                "device": device,
            })
    return {
        "schema": "splot-T0100-cost-v1",
        "method": "standalone loops=1/readouts=(1,) and "
                  "loops=2/readouts=(2,), no auxiliary prediction, no KV "
                  "reuse, one warmup and five paired repetitions per "
                  "language and shape, alternating order",
        "rows": results,
        "created_utc": utc(),
    }


# ---------------------------------------------------------------------------
# Worker


def _write_state(work, state):
    write_json(Path(work) / "worker-state.json", state)


def _write_heartbeat(work, **values):
    payload = {"ts": time.time(), "utc": utc(), **values}
    payload.update(device_memory())
    payload["rss_bytes"] = rss_bytes()
    write_json(Path(work) / "heartbeat.json", payload)


def qualify_device(work, deadline):
    """Prefer MPS only when the qualified path is safe; else CPU."""
    import torch
    level = memory_level()
    report = {
        "torch_version": torch.__version__,
        "pre_import_memory_level": level,
        "mps_available": bool(torch.backends.mps.is_available()),
        "allocator_limit_bytes": None,
        "allocator_fraction": None,
        "recommended_max_working_set_bytes": None,
        "tiny_forward": None,
        "qualified": False,
        "device": "cpu",
    }
    if report["mps_available"] and level is not None \
            and level >= MIN_MEMORY_LEVEL:
        try:
            fraction = min(0.25, CAP_MPS / (8 * 1024**3))
            torch.mps.set_per_process_memory_fraction(fraction)
            report["allocator_fraction"] = fraction
            report["allocator_limit_bytes"] = int(fraction * 8 * 1024**3)
            ids = torch.full((1, 16), 3, dtype=torch.long, device="mps")
            docs = torch.zeros_like(ids)
            positions = torch.arange(16, device="mps")[None, :]
            valid = torch.ones_like(ids, dtype=torch.bool)
            model = _tiny_model()
            with torch.no_grad():
                output = model(ids, docs, positions, valid, loops=1,
                               readouts=(1,), offset2_depths=())
            finite = bool(torch.isfinite(output.logits[1]).all())
            torch.mps.synchronize()
            report["tiny_forward"] = {
                "finite": finite, **device_memory()}
            report["qualified"] = bool(finite and level >= MIN_MEMORY_LEVEL)
            report["device"] = "mps" if report["qualified"] else "cpu"
        except Exception as exc:
            report["mps_error"] = type(exc).__name__
    if not report["qualified"]:
        torch.set_num_threads(1)
    write_json(Path(work) / "device.json", report)
    return report["device"], report


def _tiny_model():
    """Small SPLOT model used only for the MPS qualification forward."""
    from splot.dense import DenseConfig
    from splot.recurrent import RecurrentConfig
    from splot.sparse import SPLOTLM
    dense = DenseConfig(vocab_size=16384, width=32, layers=1, q_heads=2,
                        kv_heads=1, head_dim=16, intermediate=64)
    recurrence = RecurrentConfig(dense=dense, prelude=1, core=1, coda=1,
                                 max_loops=2, default_loops=1,
                                 injection="none", gdn_algorithm="chunk64")
    model = SPLOTLM(recurrence, expert_intermediate=32, pass_routers=1)
    model.eval()
    return model.to("mps")


def run_worker(inputs, work, deadline, seed=42):
    import numpy as np
    import torch

    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    for name in ("partial.jsonl", "metrics.jsonl", "telemetry.jsonl"):
        (work / name).unlink(missing_ok=True)
    state = {"status": "running", "started_utc": utc(),
             "deadline_utc": utc(deadline), "stage": "identity"}
    _write_state(work, state)
    stop = {"status": "complete", "reason": None}
    try:
        device, device_report = qualify_device(work, deadline)
        state.update(device=device, stage="verify")
        _write_state(work, state)
        identity, checkpoints, index, schedule, evidence = verify_identity(
            inputs)
        write_json(work / "identity.json", identity)
        check_deadline(deadline)
        state.update(stage="exposure")
        _write_state(work, state)
        exposure = exposure_audit(inputs, index, evidence, work)
        write_json(work / "exposure.json", exposure)
        check_deadline(deadline)
        state.update(stage="panel")
        _write_state(work, state)
        import t0099_pack as pack
        store = pack.TokenStore(inputs["token_root"])
        panel, stratified = freeze_panel(index, store)
        write_json(work / "panel.json", panel)
        if panel["descriptive_only"]:
            write_json(work / "panel-descriptive.json",
                       {"descriptive_only": True,
                        "families": panel["families"]})
        _write_heartbeat(work, stage="panel", progress=0.0)
        check_deadline(deadline)

        rows = []
        checks = {"parity": [], "causality": [], "oracle": []}
        # Checkpoint order is fixed: final first.
        for checkpoint in ("147m", "100m"):
            model = checkpoints[checkpoint]["model"].to(device)
            model.eval()
            state.update(stage=f"evaluate:{checkpoint}")
            _write_state(work, state)
            by_language = {language: [record for record in panel["records"]
                                      if record["language"] == language]
                           for language in ("en", "pl")}
            # Map frozen records back to index entries by digest.
            entry_by_digest = {_doc_digest(entry["doc_id"]): entry
                               for entry in index["entries"]}
            donor_by_digest = {_doc_digest(entry["doc_id"]): entry
                               for entry in index["entries"]}
            if checkpoint == "147m":
                # Fixed first pair checks before the full panel.
                for language in ("en", "pl"):
                    if not by_language[language]:
                        continue
                    record = by_language[language][0]
                    entry = entry_by_digest[record["doc_digest"]]
                    donor = donor_by_digest[record["donor_doc_digest"]]
                    for shape in ("A", "C"):
                        example = build_example(store, entry, shape, donor)
                        if shape == "A":
                            check_deadline(deadline)
                            checks["parity"].append(
                                parity_check(model, example, device))
                            checks["causality"].append(
                                causality_check(model, example, device))
                        check_deadline(deadline)
                        checks["oracle"].append(
                            nll_oracle_check(model, example, device))
                        _write_heartbeat(work, stage=f"checks:{checkpoint}",
                                         checkpoint=checkpoint,
                                         language=language, shape=shape)
                write_json(work / "checks.json", checks)
            for position in range(max(len(v) for v in by_language.values())):
                for language in ("en", "pl"):
                    records = by_language[language]
                    if position >= len(records):
                        continue
                    record = records[position]
                    entry = entry_by_digest[record["doc_digest"]]
                    donor = donor_by_digest[record["donor_doc_digest"]]
                    if _family_digest(entry["family"]) != \
                            record["family_digest"]:
                        raise EvalError("panel family changed")
                    for shape in SHAPES:
                        check_deadline(deadline)
                        example = build_example(store, entry, shape, donor)
                        if example["label_sha256"] != record["label_sha256"]:
                            raise EvalError("frozen label hash mismatch")
                        if example["denominator_sha256"] != \
                                record["denominator_sha256"]:
                            raise EvalError("frozen denominator mismatch")
                        result = score_example(model, example, device)
                        result.update({
                            "checkpoint": checkpoint,
                            "panel_id": record["panel_id"],
                            "family_digest": record["family_digest"],
                            "position": position,
                            "order_index": len(rows),
                        })
                        rows.append(result)
                        append_jsonl(work / "metrics.jsonl", {
                            "checkpoint": checkpoint,
                            "language": language,
                            "shape": shape,
                            "input_positions": result["input_positions"],
                            "target_bytes": result["target_bytes"],
                            "ntp_nll_1": result["lanes"]["1"]["nll_sum"],
                            "ntp_nll_2": result["lanes"]["2"]["nll_sum"],
                            "seconds": result["seconds"],
                            **result["device_memory"],
                        })
                        append_jsonl(work / "partial.jsonl", result)
                        _write_heartbeat(
                            work, stage=f"evaluate:{checkpoint}",
                            checkpoint=checkpoint, language=language,
                            position=position, shape=shape,
                            rows=len(rows),
                            progress=len(rows) / max(1, len(panel["records"])
                                                     * len(SHAPES) * 2))
            del model
            if device == "mps":
                torch.mps.empty_cache()
        evaluation = {
            "schema": "splot-T0100-evaluation-v1",
            "panel_sha256": panel["panel_sha256"],
            "checks": checks,
            "rows": rows,
            "expected_rows": len(panel["records"]) * len(SHAPES) * 2,
            "complete": len(rows) == len(panel["records"]) * len(SHAPES) * 2,
            "created_utc": utc(),
        }
        write_json(work / "evaluation.json", evaluation)
        state.update(stage="cost", rows=len(rows))
        _write_state(work, state)
        # Cost on the final checkpoint, A and C, first frozen family.
        if rows and evaluation["complete"]:
            check_deadline(deadline)
            final_model = checkpoints["147m"]["model"]
            examples = {}
            for language in ("en", "pl"):
                record = [item for item in panel["records"]
                          if item["language"] == language][0]
                entry = entry_by_digest[record["doc_digest"]]
                donor = donor_by_digest[record["donor_doc_digest"]]
                examples[language] = {
                    shape: build_example(store, entry, shape, donor)
                    for shape in ("A", "C")}
            cost = paired_cost(final_model, list(examples.items()), device,
                               deadline=deadline)
            write_json(work / "cost.json", cost)
            checks["cost"] = cost
        analysis = build_paired_analysis(evaluation)
        write_json(work / "analysis.json", analysis)
        state.update(stage="complete", rows=len(rows))
        _write_state(work, state)
        stop = {"status": "complete", "reason": None,
                "rows": len(rows), "finished_utc": utc()}
    except StopWork as exc:
        stop = {"status": "blocked", "reason": exc.reason,
                "finished_utc": utc()}
        state.update(stage="stopped", status="blocked", reason=exc.reason)
        _write_state(work, state)
    except Exception as exc:
        stop = {"status": "failed", "reason": type(exc).__name__,
                "detail": sanitize(str(exc), work, inputs),
                "finished_utc": utc()}
        state.update(stage="failed", status="failed", reason=type(exc).__name__)
        _write_state(work, state)
        raise
    finally:
        write_json(work / "stop.json", stop)
    return stop


# ---------------------------------------------------------------------------
# Supervisor


def _terminate_group(proc, grace=15.0):
    if proc.poll() is not None:
        return {"already_exited": True, "exit_code": proc.returncode}
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return {"already_exited": True, "exit_code": proc.returncode}
    deadline = time.time() + grace
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    forced = False
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        forced = True
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    orphan = False
    try:
        os.kill(proc.pid, 0)
        orphan = proc.poll() is None
    except OSError:
        orphan = False
    return {"already_exited": False, "forced_kill": forced,
            "exit_code": proc.returncode, "orphan": orphan}


def supervise(inputs, work, deadline, seed=42):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "telemetry.jsonl").unlink(missing_ok=True)
    (work / "supervisor.json").unlink(missing_ok=True)
    baseline_swap = swap_used_bytes()
    start_sample = sample_host(baseline_swap=baseline_swap)
    start_sample["phase"] = "pre_spawn"
    append_jsonl(work / "telemetry.jsonl", start_sample)
    if resource_failure({**start_sample, "swap_baseline_bytes": baseline_swap}):
        write_json(work / "supervisor.json", {
            "status": "blocked", "reason": "pre_spawn_resource_gate",
            "sample": start_sample})
        return {"status": "blocked", "reason": "pre_spawn_resource_gate"}
    env = dict(os.environ)
    env.update({"PYTHONPATH": "src:tools:tools/rep",
                "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": ""})
    command = [sys.executable, str(Path(__file__).resolve()),
               "--worker", "--inputs", str(inputs), "--work", str(work),
               "--deadline", str(deadline), "--seed", str(seed)]
    log = (work / "worker.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(command, cwd=str(ROOT), env=env,
                            stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    log.close()
    stopped = None
    samples = 0
    last_heartbeat = time.time()
    try:
        while proc.poll() is None:
            if time.time() >= deadline:
                stopped = "deadline"
                break
            heartbeat_path = work / "heartbeat.json"
            heartbeat = None
            if heartbeat_path.is_file():
                try:
                    heartbeat = read_json(heartbeat_path)
                    last_heartbeat = time.time()
                except Exception:
                    heartbeat = None
            sample = sample_host(proc.pid, baseline_swap)
            sample["phase"] = "running"
            if heartbeat:
                sample["mps_driver_bytes"] = heartbeat.get("mps_driver_bytes")
                sample["mps_current_bytes"] = heartbeat.get(
                    "mps_current_bytes")
                sample["heartbeat_stage"] = heartbeat.get("stage")
                sample["heartbeat_rows"] = heartbeat.get("rows")
            sample["elapsed_s"] = time.time() - start_sample["ts"]
            append_jsonl(work / "telemetry.jsonl", sample)
            samples += 1
            reason = resource_failure(sample)
            if reason:
                stopped = reason
                break
            if time.time() - last_heartbeat > HEARTBEAT_TIMEOUT:
                stopped = "stale_heartbeat"
                break
            time.sleep(min(SAMPLE_INTERVAL,
                           max(0.2, deadline - time.time())))
    finally:
        termination = None
        if stopped is not None:
            termination = _terminate_group(proc)
        else:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                termination = _terminate_group(proc)
        final = sample_host(None, baseline_swap)
        final["phase"] = "final"
        append_jsonl(work / "telemetry.jsonl", final)
        stopped_path = work / "stop.json"
        stop = read_json(stopped_path) if stopped_path.is_file() else {
            "status": "unknown", "reason": None}
        supervisor = {
            "schema": "splot-T0100-supervisor-v1",
            "status": ("complete" if stop.get("status") == "complete"
                       and stopped is None else "blocked"),
            "stop_reason": stopped or stop.get("reason"),
            "worker_stop": stop,
            "samples": samples,
            "min_memory_level": min(
                (row.get("memory_level") for row in read_jsonl(
                    work / "telemetry.jsonl")
                 if row.get("memory_level") is not None), default=None),
            "max_swap_used_bytes": max(
                (row.get("swap_used_bytes") or 0 for row in read_jsonl(
                    work / "telemetry.jsonl")), default=0),
            "max_child_rss_bytes": max(
                (row.get("child_rss_bytes") or 0 for row in read_jsonl(
                    work / "telemetry.jsonl")), default=0),
            "max_mps_driver_bytes": max(
                (row.get("mps_driver_bytes") or 0 for row in read_jsonl(
                    work / "telemetry.jsonl")), default=0),
            "min_disk_free_bytes": min(
                (row.get("disk_free_bytes") or MIN_DISK for row in
                 read_jsonl(work / "telemetry.jsonl")), default=None),
            "termination": termination,
            "deadline": deadline,
            "deadline_utc": utc(deadline),
            "finished_utc": utc(),
        }
        write_json(work / "supervisor.json", supervisor)
    return supervisor


# ---------------------------------------------------------------------------
# Public flow


def run_study(inputs, work, deadline, seed=42):
    supervisor = supervise(inputs, work, deadline, seed=seed)
    try:
        import t0100_study as study
        report = study.assemble(work, EVIDENCE, deadline=deadline,
                                source_commit=_head(), task_commit=_task_commit())
    except Exception as exc:
        report = {"assembled": False,
                  "error": sanitize(str(exc), work)}
    return {"supervisor": supervisor, "assembly": report}


def _git(*args):
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                            text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _head():
    return _git("rev-parse", "HEAD")


def _task_commit():
    return _git("rev-parse", "598ed5801450178207a9803da4d348e00e7ae33b")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=False,
                        default=os.environ.get("T0100_INPUTS"))
    parser.add_argument("--work", required=False,
                        default=os.environ.get("T0100_WORK"))
    parser.add_argument("--deadline", required=False, type=float,
                        default=(float(os.environ["T0100_DEADLINE"])
                                 if os.environ.get("T0100_DEADLINE") else None))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--assemble", action="store_true")
    parser.add_argument("--ci-summary", default=None)
    args = parser.parse_args(argv)
    if args.assemble:
        import t0100_study as study
        report = study.assemble(args.work, EVIDENCE, deadline=args.deadline,
                                source_commit=_head(),
                                task_commit=_task_commit(),
                                ci_summary=args.ci_summary)
        print(json.dumps(report, indent=1, sort_keys=True))
        return 0 if report.get("assembled") else 1
    if args.worker:
        for value, name in ((args.inputs, "--inputs"), (args.work, "--work"),
                            (args.deadline, "--deadline")):
            if value in (None, ""):
                raise SystemExit(f"missing {name}")
        stop = run_worker(load_inputs(args.inputs), args.work,
                          float(args.deadline), seed=args.seed)
        print(json.dumps(stop, sort_keys=True))
        return 0 if stop.get("status") == "complete" else 3
    for value, name in ((args.inputs, "--inputs"), (args.work, "--work"),
                        (args.deadline, "--deadline")):
        if value in (None, ""):
            raise SystemExit(f"missing {name}")
    deadline = float(args.deadline)
    remaining = check_deadline(deadline)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "schema": "splot-T0100-run-v1",
        "task": TASK,
        "attempt": ATTEMPT,
        "started_utc": utc(),
        "deadline_utc": utc(deadline),
        "deadline_unix": deadline,
        "remaining_at_start_s": remaining,
        "inputs": str(args.inputs),
        "work": str(work),
        "seed": args.seed,
        "source_commit": _head(),
        "task_commit": _task_commit(),
        "platform": __import__("platform").platform(),
        "machine": __import__("platform").machine(),
    }
    write_json(work / "run.json", run_meta)
    report = run_study(args.inputs, args.work, deadline, seed=args.seed)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0 if report.get("supervisor", {}).get("status") == "complete" \
        else 3


if __name__ == "__main__":
    raise SystemExit(main())
