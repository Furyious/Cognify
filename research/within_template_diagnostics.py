#!/usr/bin/env python3
"""Descriptive within-template difficulty diagnostics; not psychometric calibration.

Reports accuracy and response-time distributions by versioned template and the
generator's recorded difficulty setting. The setting is not a calibrated ability
estimate. Results are descriptive and do not establish causal difficulty.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DIFFICULTY_BANDS = [-np.inf, -0.5, 0.0, 0.5, np.inf]
DIFFICULTY_LABELS = ["<=-0.5", "(-0.5,0]", "(0,0.5]", ">0.5"]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * np.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def build_diagnostics(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"attempt_id", "item_family_id", "item_template_id", "is_correct"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
    frame = data.dropna(subset=["attempt_id", "item_family_id", "item_template_id", "is_correct"]).copy()
    if frame.empty:
        raise ValueError("No classified response rows were found.")
    if not frame["item_template_id"].astype(str).str.match(r"^p[1-9][0-9]?_[a-z0-9_]+_v1$").all():
        raise ValueError("Invalid or unclassified item_template_id values found.")
    template_families = frame["item_template_id"].astype(str).str.split("_", n=1).str[0]
    if not template_families.eq(frame["item_family_id"].astype(str)).all():
        raise ValueError("An item_template_id does not match its item_family_id.")
    if (frame.groupby("item_template_id")["item_family_id"].nunique() > 1).any():
        raise ValueError("A template ID maps to more than one paradigm family.")
    truth = frame["is_correct"].astype(str).str.lower().map(
        {"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0}
    )
    if truth.isna().any():
        raise ValueError("is_correct must contain only true/false or 1/0 values.")
    frame["is_correct"] = truth.astype(int)

    if "adaptive_context_theta" in frame:
        frame["generator_difficulty"] = pd.to_numeric(frame["adaptive_context_theta"], errors="coerce")
    else:
        frame["generator_difficulty"] = np.nan
    frame["difficulty_band"] = pd.cut(
        frame["generator_difficulty"], bins=DIFFICULTY_BANDS,
        labels=DIFFICULTY_LABELS, right=True, include_lowest=True
    ).astype("object").fillna("not_recorded")
    if "response_time_ms" in frame:
        frame["response_time_ms"] = pd.to_numeric(frame["response_time_ms"], errors="coerce")
        frame.loc[frame["response_time_ms"] < 0, "response_time_ms"] = np.nan
    else:
        frame["response_time_ms"] = np.nan

    keys = ["item_family_id", "item_template_id", "difficulty_band"]
    rows = []
    for key, group in frame.groupby(keys, dropna=False, observed=True):
        n = len(group)
        correct = int(group["is_correct"].sum())
        low, high = wilson_interval(correct, n)
        times = group["response_time_ms"].dropna()
        rows.append({
            "item_family_id": key[0],
            "item_template_id": key[1],
            "generator_difficulty_band": key[2],
            "response_count": n,
            "unique_attempts": int(group["attempt_id"].nunique()),
            "correct_count": correct,
            "proportion_correct": round(correct / n, 4),
            "accuracy_wilson_95_low": round(low, 4),
            "accuracy_wilson_95_high": round(high, 4),
            "median_response_time_ms": round(float(times.median()), 1) if len(times) else None,
            "p90_response_time_ms": round(float(times.quantile(0.9)), 1) if len(times) else None,
            "difficulty_mean": round(float(group["generator_difficulty"].mean()), 4)
                if group["generator_difficulty"].notna().any() else None,
            "interpretation": "descriptive_only_not_calibrated",
        })
    by_band = pd.DataFrame(rows).sort_values(["item_family_id", "item_template_id", "generator_difficulty_band"]).reset_index(drop=True)

    template_rows = []
    for (family, template), group in frame.groupby(["item_family_id", "item_template_id"]):
        n = len(group)
        correct = int(group["is_correct"].sum())
        low, high = wilson_interval(correct, n)
        times = group["response_time_ms"].dropna()
        difficulty = group["generator_difficulty"].dropna()
        template_rows.append({
            "item_family_id": family,
            "item_template_id": template,
            "response_count": n,
            "unique_attempts": int(group["attempt_id"].nunique()),
            "correct_count": correct,
            "proportion_correct": round(correct / n, 4),
            "accuracy_wilson_95_low": round(low, 4),
            "accuracy_wilson_95_high": round(high, 4),
            "median_response_time_ms": round(float(times.median()), 1) if len(times) else None,
            "p90_response_time_ms": round(float(times.quantile(0.9)), 1) if len(times) else None,
            "difficulty_min": round(float(difficulty.min()), 4) if len(difficulty) else None,
            "difficulty_max": round(float(difficulty.max()), 4) if len(difficulty) else None,
            "difficulty_unique_values": int(difficulty.nunique()),
            "interpretation": "descriptive_only_not_calibrated",
        })
    by_template = pd.DataFrame(template_rows).sort_values(["item_family_id", "item_template_id"]).reset_index(drop=True)
    return by_band, by_template


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--output-prefix", type=Path, default=Path("cognify-within-template"))
    args = parser.parse_args()
    data = pd.read_csv(args.input_csv, dtype={"attempt_id": str, "item_family_id": str, "item_template_id": str})
    by_band, by_template = build_diagnostics(data)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    band_path = args.output_prefix.with_name(args.output_prefix.name + "-difficulty-bands.csv")
    template_path = args.output_prefix.with_name(args.output_prefix.name + "-template-summary.csv")
    by_band.to_csv(band_path, index=False)
    by_template.to_csv(template_path, index=False)
    print(json.dumps({
        "analysis": "within_template_descriptive_diagnostics_v1",
        "production_eligible": False,
        "response_rows": int(len(data)),
        "templates": int(by_template["item_template_id"].nunique()),
        "difficulty_bands": int(len(by_band)),
        "outputs": [str(band_path), str(template_path)],
        "warning": "Generator difficulty bands are not calibrated ability levels. Repeated responses and adaptive item assignment can confound comparisons. Do not use these summaries to set live scores or claim item equivalence."
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
