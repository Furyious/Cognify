#!/usr/bin/env python3
"""Calibrate Cognify generated item variants with a conservative 2PL MML-EM model.

Input CSV columns:
  attempt_id,item_family_id,item_variant_id,is_correct

The script never produces IQ scores or population percentiles. It estimates 2PL
item parameters only for exact generated variants with sufficient observations.
It deliberately refuses under-sampled, invariant, or non-convergent items.

Requirements: Python 3.10+, numpy, pandas, scipy.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import norm

MODEL = "cognify-2pl-mml-em-v1"
D = 1.7
MIN_RESPONSES = 200
MIN_PER_CLASS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--output-prefix", type=Path, default=Path("cognify-calibration"))
    parser.add_argument("--min-responses", type=int, default=MIN_RESPONSES)
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--quadrature-points", type=int, default=41)
    parser.add_argument("--group-by", choices=("variant", "family", "template"), default="variant",
                        help="variant is exact generated-item analysis; family and template modes are exploratory only and must never feed production scoring")
    return parser.parse_args()


def logistic_probability(theta: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.clip(expit(D * a * (theta - b)), 1e-9, 1 - 1e-9)


def load_response_matrix(path: Path, group_by: str = "variant") -> tuple[pd.DataFrame, list[str], np.ndarray]:
    data = pd.read_csv(path, dtype={"attempt_id": str, "item_family_id": str, "item_variant_id": str})
    required = {"attempt_id", "item_family_id", "item_variant_id", "is_correct"}
    if group_by == "template":
        required.add("item_template_id")
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
    data = data.dropna(subset=list(required)).copy()
    if data.empty:
        raise ValueError("No complete response rows were found.")
    truth = data["is_correct"].astype(str).str.lower().map(
        {"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0}
    )
    if truth.isna().any():
        raise ValueError("is_correct must contain only true/false or 1/0 values.")
    data["is_correct"] = truth.astype(float)
    # Exact variants, reviewed templates, and paradigm families are separate analysis grains.
    # Family mode is exploratory because generated variants may differ in difficulty.
    if group_by == "variant":
        key = "item_variant_id"
        family_counts = data.groupby(key)["item_family_id"].nunique()
        if family_counts.gt(1).any():
            raise ValueError("A generated variant ID maps to more than one paradigm family.")
    elif group_by == "family":
        key = "item_family_id"
    elif group_by == "template":
        key = "item_template_id"
        template_families = data.groupby(key)["item_family_id"].nunique()
        if template_families.gt(1).any():
            raise ValueError("A template ID maps to more than one paradigm family.")
        if not data[key].astype(str).str.match(r"^p[1-9][0-9]?_[a-z0-9_]+_v1$").all():
            raise ValueError("Invalid or unclassified item_template_id values found.")
    else:
        raise ValueError("group_by must be 'variant', 'family', or 'template'.")
    if data.duplicated(["attempt_id", key]).any():
        raise ValueError(f"Duplicate attempt_id + {key} rows found.")
    matrix = data.pivot(index="attempt_id", columns=key, values="is_correct")
    return data, list(matrix.columns), matrix.to_numpy(dtype=float)


def calibrate(matrix: np.ndarray, item_ids: list[str], min_n: int,
              max_iterations: int, tolerance: float, quadrature_points: int) -> tuple[list[dict], list[dict]]:
    nodes, weights = np.polynomial.hermite.hermgauss(quadrature_points)
    theta = nodes * math.sqrt(2.0)
    prior_weights = weights / math.sqrt(math.pi)
    log_prior = np.log(prior_weights)
    n_people, n_items = matrix.shape

    eligible: list[int] = []
    diagnostics: list[dict] = []
    for j, item_id in enumerate(item_ids):
        observed = matrix[:, j]
        values = observed[np.isfinite(observed)]
        n = int(values.size)
        correct = int(values.sum())
        incorrect = n - correct
        p_correct = float(values.mean()) if n else None
        reason = "eligible"
        if n < min_n:
            reason = "insufficient_responses"
        elif min(correct, incorrect) < MIN_PER_CLASS:
            reason = "insufficient_correct_or_incorrect"
        else:
            eligible.append(j)
        diagnostics.append({
            "item_variant_id": item_id,
            "response_count": n,
            "correct_count": correct,
            "incorrect_count": incorrect,
            "proportion_correct": p_correct,
            "calibration_status": "queued" if reason == "eligible" else reason,
        })

    if not eligible:
        return [], diagnostics

    # Initialize with a=1 and a normal-ogive approximation to item difficulty.
    params = np.zeros((n_items, 2), dtype=float)
    for j in eligible:
        vals = matrix[:, j]
        vals = vals[np.isfinite(vals)]
        p = float(np.clip(vals.mean(), 0.02, 0.98))
        params[j] = (1.0, float(np.clip(-norm.ppf(p), -3.5, 3.5)))

    converged = False
    iterations = 0
    item_optimizer_success = {j: True for j in eligible}
    for iteration in range(max_iterations):
        iterations = iteration + 1
        log_posterior = np.tile(log_prior, (n_people, 1))
        for j in eligible:
            observed_rows = np.isfinite(matrix[:, j])
            y = matrix[observed_rows, j][:, None]
            a, b = params[j]
            p = logistic_probability(theta[None, :], a, b)
            contribution = y * np.log(p) + (1 - y) * np.log1p(-p)
            log_posterior[observed_rows] += contribution

        log_posterior -= logsumexp(log_posterior, axis=1)[:, None]
        posterior = np.exp(log_posterior)
        largest_change = 0.0

        for j in eligible:
            rows = np.flatnonzero(np.isfinite(matrix[:, j]))
            y = matrix[rows, j][:, None]
            w = posterior[rows, :]
            old_a, old_b = params[j]

            def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
                a = math.exp(float(x[0]))
                b = float(x[1])
                p = logistic_probability(theta[None, :], a, b)
                log_likelihood = y * np.log(p) + (1 - y) * np.log1p(-p)
                value = -float(np.sum(w * log_likelihood))

                # Analytic gradient in log(a), b coordinates.
                residual = (p - y) * D * a * (theta[None, :] - b)
                grad_log_a = float(np.sum(w * residual))
                grad_b = float(np.sum(w * (y - p) * D * a))
                return value, np.array([grad_log_a, grad_b], dtype=float)

            fit = minimize(
                objective,
                x0=np.array([math.log(old_a), old_b]),
                method="L-BFGS-B",
                jac=True,
                bounds=[(math.log(0.2), math.log(3.0)), (-4.0, 4.0)],
                options={"maxiter": 100, "ftol": 1e-10},
            )
            if not fit.success:
                item_optimizer_success[j] = False
            if not np.isfinite(fit.fun):
                continue
            new_a = math.exp(float(fit.x[0]))
            new_b = float(fit.x[1])
            largest_change = max(largest_change, abs(new_a - old_a), abs(new_b - old_b))
            params[j] = (new_a, new_b)

        if largest_change < tolerance:
            converged = True
            break

    output: list[dict] = []
    for j in eligible:
        a, b = params[j]
        at_boundary = a <= 0.205 or a >= 2.995 or abs(b) >= 3.995
        status = (
            "review_required_nonconvergence" if not converged or not item_optimizer_success[j]
            else "review_required_boundary_estimate" if at_boundary
            else "calibrated_2pl"
        )
        output.append({
            "item_variant_id": item_ids[j],
            "discrimination_a": round(float(a), 6),
            "difficulty_b": round(float(b), 6),
            "guessing_c": 0.0,
            "calibration_n": int(np.isfinite(matrix[:, j]).sum()),
            "calibration_status": status,
            "calibration_method": MODEL,
            "iterations": iterations,
            "converged": converged,
        })
        for row in diagnostics:
            if row["item_variant_id"] == item_ids[j]:
                row["calibration_status"] = status
                row["discrimination_a"] = round(float(a), 6)
                row["difficulty_b"] = round(float(b), 6)
                row["guessing_c"] = 0.0
                row["iterations"] = iterations
                break
    return output, diagnostics


def main() -> int:
    args = parse_args()
    if args.min_responses < MIN_RESPONSES:
        raise ValueError(f"--min-responses cannot be below the research pilot gate of {MIN_RESPONSES}.")
    data, item_ids, matrix = load_response_matrix(args.input_csv, args.group_by)
    parameters, diagnostics = calibrate(
        matrix, item_ids, args.min_responses, args.max_iterations,
        args.tolerance, args.quadrature_points
    )
    family_map = data.drop_duplicates("item_variant_id").set_index("item_variant_id")["item_family_id"].to_dict()
    if args.group_by == "family":
        for row in parameters:
            row["item_family_id"] = row.pop("item_variant_id")
            row["calibration_status"] = "exploratory_family_only_not_production"
            row["parameter_level"] = "family"
        for row in diagnostics:
            row["item_family_id"] = row.pop("item_variant_id")
            row["parameter_level"] = "family_exploratory"
    elif args.group_by == "template":
        template_family_map = data.drop_duplicates("item_template_id").set_index("item_template_id")["item_family_id"].to_dict()
        for row in parameters:
            template_id = row.pop("item_variant_id")
            row["item_template_id"] = template_id
            row["item_family_id"] = template_family_map[template_id]
            row["calibration_status"] = "exploratory_template_only_not_production"
            row["parameter_level"] = "template_exploratory"
        for row in diagnostics:
            template_id = row.pop("item_variant_id")
            row["item_template_id"] = template_id
            row["item_family_id"] = template_family_map.get(template_id)
            row["parameter_level"] = "template_exploratory"
    else:
        for row in parameters:
            row["item_family_id"] = family_map[row["item_variant_id"]]
            row["parameter_level"] = "exact_variant_candidate"
        for row in diagnostics:
            row["item_family_id"] = family_map.get(row["item_variant_id"])
            row["parameter_level"] = "exact_variant"

    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diagnostics).to_csv(prefix.with_name(prefix.name + "-diagnostics.csv"), index=False)
    family_summary = data.groupby("item_family_id").agg(
        response_count=("is_correct", "size"),
        unique_variants=("item_variant_id", "nunique"),
        unique_attempts=("attempt_id", "nunique"),
        proportion_correct=("is_correct", "mean"),
    ).reset_index()
    family_summary["proportion_correct"] = family_summary["proportion_correct"].round(4)
    if "response_time_ms" in data.columns:
        response_times = pd.read_csv(args.input_csv, usecols=["item_family_id", "response_time_ms"])
        family_latency = response_times.groupby("item_family_id")["response_time_ms"].mean().round(1)
        family_summary["mean_response_time_ms"] = family_summary["item_family_id"].map(family_latency)
    family_summary.to_csv(prefix.with_name(prefix.name + "-family-diagnostics.csv"), index=False)
    with prefix.with_name(prefix.name + "-parameters.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "model": MODEL,
            "group_by": args.group_by,
            "production_eligible": False,
            "scale": "latent_theta_not_IQ",
            "method": "2PL marginal maximum likelihood via EM",
            "prior": "standard_normal",
            "discrimination_constant_D": D,
            "min_responses_per_group": args.min_responses,
            "parameters": parameters,
            "warning": ("Family-level fits are exploratory and must not be treated as item parameters. " if args.group_by == "family" else "Template-level fits are exploratory and must not be treated as item parameters. " if args.group_by == "template" else "") + "Do not convert theta to IQ or percentiles without independent population norming and validation."
        }, handle, indent=2)
    print(json.dumps({
        "model": MODEL,
        "group_by": args.group_by,
        "production_eligible": False,
        "attempts": int(data["attempt_id"].nunique()),
        "response_rows": int(len(data)),
        "unique_variants": int(data["item_variant_id"].nunique()),
        "eligible_variants": len(parameters),
        "converged": bool(parameters) and all(p["converged"] for p in parameters),
        "diagnostics_csv": str(prefix.with_name(prefix.name + "-diagnostics.csv")),
        "family_diagnostics_csv": str(prefix.with_name(prefix.name + "-family-diagnostics.csv")),
        "parameters_json": str(prefix.with_name(prefix.name + "-parameters.json")),
    }, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # concise CLI failure, no partial parameter export
        print(f"Calibration failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
