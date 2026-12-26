r"""Measure paired stance changes across tone rewrites.

.\.venv\Scripts\python.exe .\src\augmentation\02_measure_tone_stability.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "data" / "augmentation" / "rewrites_pilot_2hyp_predictions.csv"
TONES = ("negativ", "neutral", "positiv")
PAIRS = (("negativ", "neutral"), ("neutral", "positiv"), ("negativ", "positiv"))
BOOTSTRAP_SAMPLES = 2000
SEED = 20261105


def bootstrap_interval(values, rng):
    """Percentile 95% CI, resampling whole source chunks."""
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return np.nan, np.nan
    estimates = [
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(BOOTSTRAP_SAMPLES)
    ]
    return np.percentile(estimates, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description="Measure stance stability across tone variants.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Prediction CSV containing all three tone variants per chunk.")
    parser.add_argument("--output", type=Path,
                        help="Summary CSV (default: <input>_tone_metrics.csv).")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    required = {"candidate_id", "stance_3", "target_tone", "predicted_stance"}
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing_columns))}")

    if data[["candidate_id", "stance_3", "target_tone", "predicted_stance"]].isna().any().any():
        raise ValueError("Prediction data contains missing values in required columns.")
    if data.duplicated(["candidate_id", "target_tone"]).any():
        raise ValueError("Each candidate_id must have only one prediction per target_tone.")
    unexpected_tones = set(data["target_tone"]) - set(TONES)
    if unexpected_tones:
        raise ValueError(f"Unexpected target tones: {', '.join(sorted(unexpected_tones))}")
    if data.groupby("candidate_id")["stance_3"].nunique().gt(1).any():
        raise ValueError("stance_3 must be consistent across tone variants of each chunk.")

    predictions = data.pivot(
        index="candidate_id", columns="target_tone", values="predicted_stance"
    ).reindex(columns=TONES)
    incomplete = predictions.isna().any(axis=1)
    if incomplete.any():
        raise ValueError(
            f"{int(incomplete.sum())} chunks do not have predictions for all three tones."
        )

    stance = data.groupby("candidate_id")["stance_3"].first().reindex(predictions.index)
    pair_changes = {
        f"{left}-{right}": predictions[left].ne(predictions[right])
        for left, right in PAIRS
    }
    per_chunk_pairwise = pd.DataFrame(pair_changes).mean(axis=1)
    any_change = predictions.nunique(axis=1).gt(1)

    rng = np.random.default_rng(SEED)
    rows = []
    groups = [("all", predictions.index)] + [
        (str(label), stance.index[stance.eq(label)])
        for label in sorted(stance.unique())
    ]

    for group_name, candidate_ids in groups:
        if len(candidate_ids) == 0:
            continue
        group_pairwise = per_chunk_pairwise.loc[candidate_ids]
        group_any = any_change.loc[candidate_ids]
        pairwise_low, pairwise_high = bootstrap_interval(group_pairwise, rng)
        rows.append({
            "group": group_name,
            "metric": "pairwise_disagreement",
            "n_chunks": len(candidate_ids),
            "n_comparisons": 3 * len(candidate_ids),
            "n_disagreements": sum(
                int(changes.loc[candidate_ids].sum()) for changes in pair_changes.values()
            ),
            "rate": group_pairwise.mean(),
            "ci_95_low": pairwise_low,
            "ci_95_high": pairwise_high,
        })
        rows.append({
            "group": group_name,
            "metric": "any_tone_change",
            "n_chunks": len(candidate_ids),
            "n_comparisons": len(candidate_ids),
            "n_disagreements": int(group_any.sum()),
            "rate": group_any.mean(),
            "ci_95_low": bootstrap_interval(group_any, rng)[0],
            "ci_95_high": bootstrap_interval(group_any, rng)[1],
        })
        for pair_name, changes in pair_changes.items():
            pair_values = changes.loc[candidate_ids]
            low, high = bootstrap_interval(pair_values, rng)
            rows.append({
                "group": group_name,
                "metric": f"flip_{pair_name}",
                "n_chunks": len(candidate_ids),
                "n_comparisons": len(candidate_ids),
                "n_disagreements": int(pair_values.sum()),
                "rate": pair_values.mean(),
                "ci_95_low": low,
                "ci_95_high": high,
            })

    summary = pd.DataFrame(rows)
    output = args.output or args.input.with_name(f"{args.input.stem}_tone_metrics.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    print(summary.to_string(index=False, formatters={
        "rate": "{:.1%}".format,
        "ci_95_low": "{:.1%}".format,
        "ci_95_high": "{:.1%}".format,
    }))
    print(f"\nSaved metrics to {output}")


if __name__ == "__main__":
    main()
