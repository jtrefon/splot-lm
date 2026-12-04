"""T0087 attempt-004 checkpoint identity and anchored-D2 benchmark harness.

The harness verifies all six pinned T0082 A2 checkpoints before touching a
device.  On a working CUDA device it runs exactness controls and paired warmed
D0 / shallow joint D2 / anchored D2 timings on frozen authored bilingual
prompts.  Without a device it records a blocked timing stage, while the CPU
smoke path can still exercise the real 6M checkpoint for token exactness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TOOLS))

import t0050_pretraining as t50
import t0066_mtp_common as mtp
from experiment import parameter_digest
from splot.fast_decode import (DeviceRunner, decode_d0, decode_d2_anchored,
                               decode_d2_joint)
from splot.speculative import ModelRunner
from speculation_trace import run_d0

PROMPTS = [
    {
        "id": "river-valley",
        "pl": ("Rzeka płynie wolno przez dolinę. Na jej brzegach rosną wierzby, "
               "a woda odbija poranne światło. Rolnik sprawdza poziom wody i "
               "zapisuje obserwacje w notesie. W oddali widać most, którym "
               "przejeżdżają rowery i małe samochody. Mieszkańcy mówią, że "
               "wiosną poziom wody podnosi się, dlatego wały wymagają "
               "regularnej kontroli."),
        "en": ("The river moves slowly through the valley. Willows grow along "
               "its banks, and the water reflects the morning light. A farmer "
               "checks the water level and records observations in a notebook. "
               "In the distance a bridge carries bicycles and small cars. "
               "Residents say the water rises in spring, so the embankments "
               "need regular inspection."),
    },
    {
        "id": "workshop",
        "pl": ("W warsztacie panuje porządek. Narzędzia wiszą na tablicy, a "
               "drewniane półki mieszczą pudełka ze śrubami. Mechanik mierzy "
               "element, sprawdza luz i zapisuje wynik. Kiedy silnik pracuje "
               "nierówno, najpierw sprawdza się zapłon, potem dopływ paliwa. "
               "Dobra diagnoza wymaga cierpliwości i powtarzalnych pomiarów."),
        "en": ("The workshop is orderly. Tools hang on a board, and wooden "
               "shelves hold boxes of screws. A mechanic measures a part, "
               "checks the clearance and records the result. When an engine "
               "runs unevenly, the ignition is checked first, then the fuel "
               "supply. Good diagnosis requires patience and repeatable "
               "measurements."),
    },
    {
        "id": "library",
        "pl": ("W czytelni panuje cisza. Studenci przygotowują notatki z "
               "historii i biologii. Bibliotekarz pokazuje, jak korzystać z "
               "katalogu i jak odróżnić źródło pierwotne od opracowania. Na "
               "stole leży mapa regionu z zaznaczonymi szlakami handlowymi. "
               "Dyskusja dotyczy tego, które dokumenty są wiarygodne i jak "
               "cytować je w pracy."),
        "en": ("The reading room is quiet. Students prepare notes on history "
               "and biology. A librarian explains how to use the catalogue and "
               "how to distinguish a primary source from a later study. A map "
               "of the region lies on the table, with trade routes marked. The "
               "discussion concerns which documents are reliable and how to "
               "cite them in an essay."),
    },
    {
        "id": "laboratory",
        "pl": ("W laboratorium przygotowano próbki do pomiaru. Badacze sprawdzają "
               "temperaturę, ciśnienie i wilgotność powietrza. Każdy wynik "
               "trafia do tabeli razem z godziną i numerem próbki. Przed "
               "kolejnym etapem trzeba skalibrować przyrząd i zapisać warunki "
               "eksperymentu. Powtarzalność jest ważniejsza niż jeden "
               "spektakularny wynik."),
        "en": ("Samples are prepared for measurement in the laboratory. The "
               "researchers check temperature, pressure and humidity. Every "
               "result goes into a table with the time and sample number. "
               "Before the next stage the instrument must be calibrated and "
               "the experimental conditions recorded. Reproducibility matters "
               "more than one spectacular result."),
    },
    {
        "id": "market",
        "pl": ("Na targu sprzedawcy rozkładają warzywa i owoce. Ceny zmieniają "
               "się wraz z porą roku, a kupujący porównują jakość i koszt. "
               "Handlarz wyjaśnia, że transport i magazynowanie wpływają na "
               "cenę bardziej niż sam popyt. W notatkach zapisuje ilość "
               "towaru, przychód i koszty. Mały biznes uczy się planowania "
               "każdego dnia."),
        "en": ("At the market, vendors arrange vegetables and fruit. Prices "
               "change with the season, and buyers compare quality and cost. A "
               "trader explains that transport and storage affect price more "
               "than demand alone. The notebook records quantity, revenue and "
               "costs. A small business learns planning every day."),
    },
    {
        "id": "weather",
        "pl": ("Prognoza pogody opiera się na wielu pomiarach. Stacje "
               "meteorologiczne mierzą temperaturę, wiatr i opady. Modele "
               "numeryczne dzielą atmosferę na siatkę i obliczają zmiany w "
               "czasie. Prognoza na kolejny dzień jest zwykle dokładniejsza "
               "niż prognoza na tydzień. Meteorolodzy porównują scenariusze i "
               "ostrzegają przed gwałtownymi zjawiskami."),
        "en": ("Weather forecasting depends on many measurements. Weather "
               "stations measure temperature, wind and precipitation. "
               "Numerical models divide the atmosphere into a grid and "
               "compute changes over time. Tomorrow's forecast is usually more "
               "accurate than next week's. Meteorologists compare scenarios "
               "and warn about severe events."),
    },
    {
        "id": "software",
        "pl": ("Programista czyta opis błędu i odtwarza problem na małym "
               "przykładzie. Następnie sprawdza dziennik, porównuje wersje i "
               "pisze test, który powinien ujawnić regresję. Dopiero potem "
               "zmienia kod. Dobra naprawa jest mała, zrozumiała i możliwa do "
               "wycofania. Zespół zapisuje przyczynę, aby podobny błąd nie "
               "powrócił."),
        "en": ("A programmer reads a bug report and reproduces the problem on "
               "a small example. Then they inspect the log, compare versions "
               "and write a test that should expose the regression. Only after "
               "that do they change the code. A good fix is small, "
               "understandable and reversible. The team records the cause so "
               "the same bug does not return."),
    },
    {
        "id": "history",
        "pl": ("Historyk porównuje kronikę z rachunkami miejskimi i listami. "
               "Każde źródło powstało w innym celu, więc trzeba pytać, kto je "
               "napisał i dla kogo. Daty, nazwy miejsc i osoby należy sprawdzać "
               "w kilku przekazach. Interpretacja zmienia się, gdy odkryte "
               "zostaną nowe dokumenty. Rzetelna opowieść o przeszłości "
               "oddziela świadectwo od hipotezy."),
        "en": ("A historian compares a chronicle with municipal accounts and "
               "letters. Each source was written for a different purpose, so "
               "one must ask who wrote it and for whom. Dates, place names and "
               "people should be checked across several witnesses. "
               "Interpretation changes when new documents are discovered. A "
               "reliable account of the past separates testimony from "
               "hypothesis."),
    },
]


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                     allow_nan=False) + "\n")


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_records(path):
    if not path.exists():
        return []
    rows = []
    for arm, sizes in load(path)["items"].items():
        for size, row in sizes.items():
            rows.append({"arm": arm, "size": size, **row})
    return rows


def verify_checkpoint_files(rows, roots):
    results = []
    for row in rows:
        candidates = [Path(root) / "arms" / row["arm"] /
                      f"checkpoint-{row['size']}.pt" for root in roots]
        path = next((item for item in candidates if item.exists()), None)
        item = {"arm": row["arm"], "size": row["size"],
                "expected_sha256": row["sha256"],
                "expected_bytes": row["bytes"], "path_found": path is not None}
        if path is not None:
            item["path"] = str(path)
            item["bytes"] = path.stat().st_size
            item["sha256"] = sha_file(path)
            item["hash_match"] = item["sha256"] == row["sha256"]
            item["bytes_match"] = item["bytes"] == row["bytes"]
        results.append(item)
    return results


def verify_checkpoint_identity(rows, config_paths, tokenizer_path,
                               manifest_sha256, panel_sha256):
    tokenizer_sha = sha_file(tokenizer_path)
    config_cache = {}
    identity = []
    for row in rows:
        if not row.get("path"):
            continue
        arm = row["arm"]
        config_path = config_paths.get(arm, config_paths["default"])
        if arm not in config_cache:
            config_cache[arm] = mtp.load(config_path)
        config = config_cache[arm]
        config_sha = mtp.sha(config)
        state = torch.load(row["path"], map_location="cpu", weights_only=True)
        meta = state.get("identity", {})
        model, family, _ = t50.build_model(config, "cpu")
        model.load_state_dict(state["model"])
        model.eval()
        digest = parameter_digest(model)
        expected_digest = row.get("model_digest")
        tokenizer_recorded = (meta.get("tokenizer_artifact_sha256")
                              or meta.get("tokenizer_sha256"))
        item = {
            "arm": arm, "size": row["size"],
            "step": state.get("step"),
            "content_tokens": state.get("content_tokens"),
            "config_path": str(config_path),
            "config_sha256": meta.get("config_sha256"),
            "config_expected": config_sha,
            "tokenizer_sha256": tokenizer_recorded,
            "tokenizer_expected": tokenizer_sha,
            "manifest_sha256": meta.get("manifest_sha256"),
            "manifest_expected": manifest_sha256,
            "panel_sha256": meta.get("panel_sha256"),
            "panel_expected": panel_sha256 if meta.get("panel_sha256") else None,
            "family": family,
            "model_digest": digest,
            "model_digest_expected": expected_digest,
        }
        checks = {
            "config": item["config_sha256"] == item["config_expected"],
            "manifest": item["manifest_sha256"] == item["manifest_expected"],
            "tokenizer": (item["tokenizer_sha256"] is None
                          or item["tokenizer_sha256"] == item["tokenizer_expected"]),
            "panel": (item["panel_expected"] is None
                      or item["panel_sha256"] == item["panel_expected"]),
            "model_digest": (expected_digest is None
                             or digest == expected_digest),
        }
        item["checks"] = checks
        item["identity_match"] = all(checks.values())
        identity.append(item)
        del model
    return identity


def device_probe():
    import subprocess
    probe = {"torch": torch.__version__, "compiled_cuda": torch.version.cuda}
    try:
        process = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20)
        probe["nvidia_smi_rc"] = process.returncode
        probe["nvidia_smi_stdout"] = process.stdout.strip()
        probe["nvidia_smi_stderr"] = process.stderr.strip()
    except Exception as exc:
        probe["nvidia_smi_error"] = f"{type(exc).__name__}: {exc}"
    try:
        probe["available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        probe["available"] = False
        probe["error"] = f"{type(exc).__name__}: {exc}"
        return probe
    if probe["available"]:
        try:
            probe["name"] = torch.cuda.get_device_name(0)
            free, total = torch.cuda.mem_get_info(0)
            probe["free_bytes"] = int(free)
            probe["total_bytes"] = int(total)
        except Exception as exc:
            probe["available"] = False
            probe["error"] = f"{type(exc).__name__}: {exc}"
    return probe


def prompt_ids(tokenizer, text, context):
    ids = list(tokenizer.encode(text).ids)
    if not ids:
        raise ValueError("empty authored prompt")
    while len(ids) < context:
        ids.extend(ids[:context - len(ids)])
    return ids[:context]


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def cache_bytes(prefix):
    return tensor_bytes(prefix.cache.states)


def timed(fn, device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    value = fn()
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return value, time.perf_counter() - start


def sha_tokens(tokens):
    return hashlib.sha256(
        json.dumps(list(tokens), separators=(",", ":")).encode()).hexdigest()


def cpu_smoke(args, checkpoint=None):
    checkpoint = Path(checkpoint or args.cpu_smoke_checkpoint)
    config = mtp.load(args.config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model, family, _ = t50.build_model(config, "cpu")
    model.load_state_dict(state["model"])
    model.eval()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prompt = prompt_ids(tokenizer, PROMPTS[0]["pl"] + " " + PROMPTS[0]["en"],
                        32)
    target = DeviceRunner(model, loops=2, readouts=(2,), device="cpu")
    anchored = DeviceRunner(model, loops=2, readouts=(2,),
                            offset2_depths=(2,), device="cpu")
    joint = DeviceRunner(model, loops=2, readouts=(1, 2),
                         offset2_depths=(1,), device="cpu")
    budget = 3
    d0 = decode_d0(target, prompt, budget)
    ref = run_d0(ModelRunner(model, 2), prompt, budget, greedy=True)
    jt = decode_d2_joint(joint, prompt, budget)
    an = decode_d2_anchored(anchored, prompt, budget)
    return {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha_file(checkpoint),
        "prompt_tokens": len(prompt),
        "generated": budget,
        "d0_sha256": sha_tokens(d0.tokens),
        "reference_sha256": sha_tokens(ref.tokens),
        "joint_sha256": sha_tokens(jt.tokens),
        "anchored_sha256": sha_tokens(an.tokens),
        "tokens_equal": d0.tokens == ref.tokens == jt.tokens == an.tokens,
        "anchored_first_accepted": an.first_accepted,
        "anchored_first_proposed": an.first_proposed,
        "anchored_second_accepted": an.second_accepted,
        "anchored_second_proposed": an.second_proposed,
        "anchored_second_verified": an.second_verified,
        "anchored_target_calls": an.target_calls,
        "joint_target_calls": jt.target_calls,
        "family": family,
        "passed": d0.tokens == ref.tokens == jt.tokens == an.tokens,
    }


def _run_system(system, prompt, args, device, target, joint, anchored,
                model, *, measure=False):
    if measure and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if system == "D0":
        prefix, prefill = timed(
            lambda: target.advance(None, prompt), device)
        result, decode = timed(
            lambda: decode_d0(target, prompt, args.generate,
                              prefix=prefix), device)
        _, ttft = timed(
            lambda: decode_d0(target, prompt, 1, prefix=prefix), device)
        calls = result.target_calls
        shallow_calls = 0
    elif system == "D2-shallow":
        # One joint prefill, used by both draft and target in the shared prefix.
        prefix, prefill = timed(
            lambda: joint.advance(None, prompt), device)
        result, decode = timed(
            lambda: decode_d2_joint(
                joint, prompt, args.generate, prefix=prefix), device)
        _, ttft = timed(
            lambda: decode_d2_joint(
                joint, prompt, 1, prefix=prefix), device)
        calls = result.target_calls
        shallow_calls = result.shallow_calls
    elif system == "D2-anchored":
        prefix, prefill = timed(
            lambda: anchored.advance(None, prompt), device)
        result, decode = timed(
            lambda: decode_d2_anchored(
                anchored, prompt, args.generate, prefix=prefix), device)
        _, ttft = timed(
            lambda: decode_d2_anchored(
                anchored, prompt, 1, prefix=prefix), device)
        calls = result.target_calls
        shallow_calls = 0
    else:
        raise ValueError(system)
    if measure and torch.device(device).type == "cuda":
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
    else:
        peak_allocated = peak_reserved = None
    total = prefill + decode
    second_verified = getattr(result, "second_verified", 0)
    return {
        "system": system,
        "prefill_seconds": prefill,
        "decode_seconds": decode,
        "total_seconds": total,
        "end_to_end_seconds": total,
        "ttft_seconds": prefill + ttft,
        "tokens": len(result.tokens),
        "tokens_sha256": sha_tokens(result.tokens),
        "tokens_per_second": (len(result.tokens) / total) if total else None,
        "target_calls": calls,
        "shallow_calls": shallow_calls,
        "target_head_calls": calls,
        "shallow_head_calls": shallow_calls,
        "proposed": result.proposed,
        "accepted": result.accepted,
        "rejected": result.rejected,
        "correction": result.correction,
        "bonus": result.bonus,
        "first_accepted": result.first_accepted,
        "first_proposed": result.first_proposed,
        "second_accepted": result.second_accepted,
        "second_proposed": result.second_proposed,
        "second_verified": second_verified,
        "conditional_offset2_acceptance": (
            result.second_accepted / second_verified
            if second_verified else None),
        "cache_bytes": cache_bytes(result.prefix),
        "processed_positions": len(prompt) + len(result.tokens),
        "modeled_macs": int(model.parameter_count()) *
        (len(prompt) + len(result.tokens)),
        "mac_accounting": "parameter_positions_proxy_not_measured_flops",
        "peak_cuda_allocated_bytes": peak_allocated,
        "peak_cuda_reserved_bytes": peak_reserved,
    }


def cuda_benchmark(args):
    config = mtp.load(args.config)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    device = args.device
    contexts = list(args.contexts)
    for context in args.long_contexts:
        if context not in contexts:
            contexts.append(context)
    prompts = []
    for family in PROMPTS:
        for language in ("pl", "en"):
            text = family[language]
            for context in contexts:
                prompts.append({
                    "family": family["id"], "language": language,
                    "context": context,
                    "tokens": prompt_ids(tokenizer, text, context),
                })
    correctness = []
    failures = 0
    for row in args.checkpoint_matrix:
        state = torch.load(row["path"], map_location="cpu",
                           weights_only=True)
        model, family, _ = t50.build_model(config, device)
        model.load_state_dict(state["model"])
        model.eval()
        target = DeviceRunner(model, loops=2, readouts=(2,), device=device)
        joint = DeviceRunner(model, loops=2, readouts=(1, 2),
                             offset2_depths=(1,), device=device)
        anchored = DeviceRunner(model, loops=2, readouts=(2,),
                                offset2_depths=(2,), device=device)
        reference = ModelRunner(model, 2)
        for prompt in prompts:
            try:
                d0 = decode_d0(target, prompt["tokens"], args.generate)
                ref = run_d0(reference, prompt["tokens"], args.generate,
                             greedy=True)
                jt = decode_d2_joint(joint, prompt["tokens"], args.generate)
                an = decode_d2_anchored(anchored, prompt["tokens"],
                                        args.generate)
                ok = d0.tokens == ref.tokens == jt.tokens == an.tokens
            except torch.cuda.OutOfMemoryError:
                correctness.append({
                    "arm": row["arm"], "size": row["size"],
                    "family": prompt["family"], "language": prompt["language"],
                    "context": prompt["context"], "tokens_equal": None,
                    "skipped": "cuda_out_of_memory",
                })
                torch.cuda.empty_cache()
                continue
            failures += 0 if ok else 1
            correctness.append({
                "arm": row["arm"], "size": row["size"],
                "family": prompt["family"], "language": prompt["language"],
                "context": prompt["context"], "tokens_equal": ok,
                "output_sha256": sha_tokens(d0.tokens),
                "anchored_first_accepted": an.first_accepted,
                "anchored_first_proposed": an.first_proposed,
                "anchored_second_accepted": an.second_accepted,
                "anchored_second_proposed": an.second_proposed,
                "anchored_second_verified": an.second_verified,
            })
        del model
    if failures:
        return {
            "correctness": correctness,
            "runs": [],
            "comparisons": {},
            "correctness_failures": failures,
            "passed": False,
            "reason": "correctness_failed; timing not run",
            "contexts": contexts,
        }
    all_systems = []
    skipped = []
    for row in args.checkpoint_matrix:
        state = torch.load(row["path"], map_location="cpu",
                           weights_only=True)
        model, family, _ = t50.build_model(config, device)
        model.load_state_dict(state["model"])
        model.eval()
        target = DeviceRunner(model, loops=2, readouts=(2,), device=device)
        joint = DeviceRunner(model, loops=2, readouts=(1, 2),
                             offset2_depths=(1,), device=device)
        anchored = DeviceRunner(model, loops=2, readouts=(2,),
                                offset2_depths=(2,), device=device)
        # Warmed, unrecorded pass per system/prompt/context.
        for prompt in prompts:
            for system in ("D0", "D2-shallow", "D2-anchored"):
                try:
                    _run_system(system, prompt["tokens"], args, device,
                                target, joint, anchored, model)
                except torch.cuda.OutOfMemoryError:
                    skipped.append({"arm": row["arm"], "size": row["size"],
                                    "family": prompt["family"],
                                    "language": prompt["language"],
                                    "context": prompt["context"],
                                    "system": system,
                                    "reason": "cuda_out_of_memory"})
                    torch.cuda.empty_cache()
        for repeat in range(args.repeats):
            order = ("D0", "D2-shallow", "D2-anchored")
            if repeat % 3 == 1:
                order = ("D2-shallow", "D2-anchored", "D0")
            elif repeat % 3 == 2:
                order = ("D2-anchored", "D0", "D2-shallow")
            for prompt in prompts:
                for system in order:
                    try:
                        entry = _run_system(
                            system, prompt["tokens"], args, device, target,
                            joint, anchored, model, measure=True)
                    except torch.cuda.OutOfMemoryError:
                        skipped.append({"arm": row["arm"], "size": row["size"],
                                        "family": prompt["family"],
                                        "language": prompt["language"],
                                        "context": prompt["context"],
                                        "system": system,
                                        "reason": "cuda_out_of_memory"})
                        torch.cuda.empty_cache()
                        continue
                    entry.update({
                        "arm": row["arm"], "size": row["size"],
                        "repeat": repeat, "family": prompt["family"],
                        "language": prompt["language"],
                        "context": prompt["context"],
                    })
                    all_systems.append(entry)
        del model
    comparisons = {}
    by_family_context = []
    required_contexts = set(args.contexts)
    for context in contexts:
        if context not in required_contexts:
            continue
        for row in args.checkpoint_matrix:
            for prompt in prompts:
                if prompt["context"] != context:
                    continue
                d0 = [item["total_seconds"] for item in all_systems
                      if item["arm"] == row["arm"]
                      and item["size"] == row["size"]
                      and item["family"] == prompt["family"]
                      and item["language"] == prompt["language"]
                      and item["context"] == context
                      and item["system"] == "D0"]
                if not d0:
                    continue
                for system in ("D2-shallow", "D2-anchored"):
                    candidate = [item["total_seconds"] for item in all_systems
                                 if item["arm"] == row["arm"]
                                 and item["size"] == row["size"]
                                 and item["family"] == prompt["family"]
                                 and item["language"] == prompt["language"]
                                 and item["context"] == context
                                 and item["system"] == system]
                    if not candidate:
                        continue
                    reduction = 1 - statistics.median(candidate) / \
                        statistics.median(d0)
                    by_family_context.append({
                        "arm": row["arm"], "size": row["size"],
                        "family": prompt["family"],
                        "language": prompt["language"],
                        "context": context, "system": system,
                        "reduction": reduction,
                        "paired_repeats": min(len(d0), len(candidate)),
                    })
    for system in ("D2-shallow", "D2-anchored"):
        selected = [item["reduction"] for item in by_family_context
                    if item["system"] == system]
        if selected:
            comparisons[system] = {
                "cells": len(selected),
                "median_reduction": statistics.median(selected),
                "min_cell_reduction": min(selected),
                "target_10pct": statistics.median(selected) >= .10,
                "no_5pct_regression": min(selected) >= -.05,
                "required_contexts": sorted(required_contexts),
            }
        else:
            comparisons[system] = {
                "cells": 0, "median_reduction": None,
                "min_cell_reduction": None, "target_10pct": False,
                "no_5pct_regression": False,
                "required_contexts": sorted(required_contexts),
            }
    required_pass = (
        comparisons.get("D2-anchored", {}).get("target_10pct", False)
        and comparisons.get("D2-anchored", {}).get("no_5pct_regression", False)
    )
    return {
        "correctness": correctness,
        "runs": all_systems,
        "skipped_cells": skipped,
        "by_family_context": by_family_context,
        "comparisons": comparisons,
        "correctness_failures": failures,
        "required_contexts": sorted(required_contexts),
        "long_contexts": [value for value in contexts
                          if value not in required_contexts],
        "gate_system": "D2-anchored",
        "passed": required_pass and not failures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--checkpoint-roots", nargs="+", type=Path,
                        required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-i0", type=Path)
    parser.add_argument("--config-i1", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--contexts", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--long-contexts", nargs="+", type=int,
                        default=[2048, 4096])
    parser.add_argument("--generate", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--cpu-smoke-all", action="store_true")
    parser.add_argument("--cpu-smoke-checkpoint", type=Path)
    args = parser.parse_args()
    if args.generate < 1 or args.repeats < 1:
        raise SystemExit("generate and repeats must be positive")
    rows = checkpoint_records(args.checkpoints)
    files = verify_checkpoint_files(rows, args.checkpoint_roots)
    by_key = {(row["arm"], row["size"]): row for row in files}
    for row in rows:
        row.update(by_key[(row["arm"], row["size"])])
    args.checkpoint_matrix = [row for row in rows if row.get("path")]
    panel_sha = sha_file(args.panel) if args.panel and args.panel.exists() else None
    identity = []
    config_paths = {
        "default": args.config,
        "I0": args.config_i0 or args.config,
        "I1": args.config_i1 or args.config,
    }
    if not args.verify_only:
        identity = verify_checkpoint_identity(
            rows, config_paths, args.tokenizer, args.manifest_sha256,
            panel_sha)
    device = device_probe()
    result = {
        "schema": "splot-t0087-anchored-benchmark-v1",
        "checkpoint_files": files,
        "checkpoint_identity": identity,
        "checkpoint_files_passed": bool(files) and all(
            row.get("hash_match") and row.get("bytes_match") for row in files),
        "device": device,
        "contexts": args.contexts,
        "generated_tokens": args.generate,
        "repeats": args.repeats,
        "prompt_families": len(PROMPTS),
        "prompt_languages": ["pl", "en"],
        "training_performed": False,
    }
    if args.cpu_smoke or args.cpu_smoke_all:
        runs = []
        if args.cpu_smoke_all:
            for row in files:
                if row["arm"] != "I0" or row["size"] not in (
                        "6000000", "12000000", "final"):
                    continue
                runs.append(cpu_smoke(args, Path(row["path"])))
        else:
            checkpoint = args.cpu_smoke_checkpoint
            if checkpoint is None:
                checkpoint = Path(files[0]["path"])
            runs.append(cpu_smoke(args, checkpoint))
        result["cpu_smoke"] = {
            "runs": runs,
            "passed": all(run["passed"] for run in runs),
            "checkpoints": len(runs),
        }
        if len(runs) == 1:
            result["cpu_smoke"].update(runs[0])
    if args.verify_only or not device.get("available"):
        result["status"] = "blocked_device"
        result["reason"] = ("CUDA device unavailable; paired timing gate not "
                            "qualified. Checkpoint identity and CPU tests are "
                            "reported separately.")
        write(args.out, result)
        print(json.dumps({"status": result["status"],
                          "checkpoint_files_passed":
                          result["checkpoint_files_passed"],
                          "device": device,
                          "cpu_smoke": result.get("cpu_smoke")},
                         indent=2))
        return 0
    benchmark = cuda_benchmark(args)
    result.update(benchmark)
    result["status"] = "passed" if benchmark["passed"] else "failed"
    write(args.out, result)
    print(json.dumps({"status": result["status"],
                      "comparisons": benchmark["comparisons"],
                      "correctness_failures": benchmark["correctness_failures"]},
                     indent=2))
    return 0 if benchmark["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
