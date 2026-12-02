#!/usr/bin/env python3
"""T0080 stability diagnostics: GDN-2 amplification vs KDA+ no-write bound."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from splot.stable_delta import (asymmetric_erase_norm, gdn2_erase,
                                gdn2_scan, kda_plus_erase, kda_plus_scan,
                                operator_norm, paper_adversarial_sequence)


def _random_diagnostics(seed: int, dim: int = 6, steps: int = 32) -> dict:
    generator = torch.Generator().manual_seed(seed)
    k = torch.randn(dim, generator=generator, dtype=torch.float64)
    k = k / torch.linalg.vector_norm(k)
    b = torch.rand(dim, generator=generator, dtype=torch.float64)
    gdn = gdn2_erase(k, b)
    kda = kda_plus_erase(k, b)
    state = torch.randn(dim, 1, generator=generator, dtype=torch.float64)
    gdn_norms = []
    kda_norms = []
    gdn_current = state / torch.linalg.matrix_norm(state)
    kda_current = gdn_current.clone()
    for index in range(steps):
        g = torch.full((1, dim), -0.01, dtype=torch.float64)
        key = k.reshape(1, dim)
        erase = b.reshape(1, dim)
        write = torch.full((1, 1, 1), 0.5, dtype=torch.float64)
        zero_v = torch.zeros((1, 1), dtype=torch.float64)
        zero_q = torch.zeros((1, dim), dtype=torch.float64)
        # One no-write transition at a time, using the same key/gates.
        _, gdn_current = gdn2_scan(
            zero_q.unsqueeze(0), key.unsqueeze(0), zero_v.unsqueeze(0),
            g.unsqueeze(0), erase.unsqueeze(0), write,
            gdn_current.unsqueeze(0))
        _, kda_current = kda_plus_scan(
            zero_q.unsqueeze(0), key.unsqueeze(0), zero_v.unsqueeze(0),
            g.unsqueeze(0), erase.unsqueeze(0), write,
            kda_current.unsqueeze(0))
        gdn_current = gdn_current[0]
        kda_current = kda_current[0]
        gdn_norms.append(float(torch.linalg.matrix_norm(gdn_current)))
        kda_norms.append(float(torch.linalg.matrix_norm(kda_current)))
    mu = float(torch.dot(k, b * k))
    shear = float(torch.linalg.vector_norm(b * k - mu * k))
    return {
        "seed": seed,
        "dim": dim,
        "mu": mu,
        "shear": shear,
        "gdn2_erase_norm": operator_norm(gdn),
        "kda_plus_erase_norm": operator_norm(kda),
        "asymmetric_closed_form": asymmetric_erase_norm(k, b),
        "non_normal_commutator_norm": float(
            torch.linalg.matrix_norm(gdn @ gdn.T - gdn.T @ gdn)),
        "gdn2_no_write_final_over_initial": gdn_norms[-1] / gdn_norms[0],
        "kda_plus_no_write_final_over_initial": kda_norms[-1] / kda_norms[0],
        "gdn2_no_write_max": max(gdn_norms),
        "kda_plus_no_write_max": max(kda_norms),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=128)
    args = parser.parse_args(argv)
    paper64 = paper_adversarial_sequence(steps=args.steps,
                                          dtype=torch.float64)
    paper32 = paper_adversarial_sequence(steps=args.steps,
                                          dtype=torch.float32)
    random_rows = [_random_diagnostics(seed) for seed in (0, 1, 2)]
    result = {
        "schema": "splot-T0080-stability-v1",
        "paper_sequence": paper64,
        "paper_sequence_fp32": paper32,
        "random_no_write": random_rows,
        "checks": {
            "paper_gdn2_growth": paper64["gdn2_final_over_initial"] > 1.0,
            "paper_kda_plus_nonexpansive":
                paper64["kda_plus_final_over_initial"] <= 1.0,
            "paper_lambda_matches":
                abs(paper64["gdn2_final_over_initial"]
                    - paper64["theoretical_final_over_initial"]) < 1e-9,
            "random_kda_plus_nonexpansive": all(
                row["kda_plus_no_write_final_over_initial"] <= 1.0 + 1e-12
                for row in random_rows),
            "random_asymmetric_nonnormal": all(
                row["non_normal_commutator_norm"] > 0
                for row in random_rows),
        },
        "limitations": [
            "No-write transition diagnostics only; writes can accumulate.",
            "The random rows are deterministic synthetic gates, not model data.",
            "No claim of global stability or trained quality.",
        ],
    }
    result["status"] = ("passed" if all(result["checks"].values())
                        else "failed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True,
                                   allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
