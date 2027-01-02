r"""Compare two-hypothesis stance scores by tone within each gold stance.

PowerShell, from the repository root:
    .\.venv-labelstudio\Scripts\python.exe .\src\NLI-Models\07_tone_prediction_shift.py

The default inputs are the full Political DEBATE two-hypothesis predictions
and the labelled dataset. The output is a CSV with speech-clustered bootstrap
confidence intervals for mean(p_pro - p_contra) in negative versus positive
texts.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREDICTIONS = ROOT / "data" / "nli" / "nli_political_debate_2hyp_full_predictions.csv"
DEFAULT_METADATA = ROOT / "data" / "processed" / "main_dataset.csv"
DEFAULT_OUTPUT = ROOT / "data" / "results" / "tone_prediction_shift.csv"
STANCES = ("contra", "neutral", "pro")
NEGATIVE = "negativ"
POSITIVE = "positiv"


def bootstrap_difference(cluster_stats, repetitions, rng):
    differences = []
    attempts = 0
    max_attempts = repetitions * 10

    while len(differences) < repetitions and attempts < max_attempts:
        attempts += 1
        sample = cluster_stats[rng.integers(0, len(cluster_stats), size=len(cluster_stats))]
        negative_n = sample[:, 0].sum()
        positive_n = sample[:, 2].sum()
        if negative_n == 0 or positive_n == 0:
            continue
        differences.append(
            sample[:, 1].sum() / negative_n - sample[:, 3].sum() / positive_n
        )

    if len(differences) != repetitions:
        raise RuntimeError(
            f"Could not produce {repetitions} valid bootstrap samples; "
            f"produced {len(differences)}."
        )
    return np.quantile(differences, [0.025, 0.975])


def main():
    parser = argparse.ArgumentParser(
        description="Compare Political DEBATE stance scores by tone within gold stance."
    )
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()

    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be at least 1")

    predictions = pd.read_csv(args.predictions)
    required = {
        "candidate_id", "stance_3", "tone", "p_pro", "p_contra", "split"
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"Prediction CSV is missing columns: {sorted(missing)}")
    if predictions["candidate_id"].isna().any():
        raise ValueError("Prediction CSV contains missing candidate_id values.")
    if predictions["candidate_id"].duplicated().any():
        raise ValueError("Prediction CSV contains duplicate candidate_id values.")

    predictions["p_pro"] = pd.to_numeric(predictions["p_pro"], errors="coerce")
    predictions["p_contra"] = pd.to_numeric(predictions["p_contra"], errors="coerce")
    scores = predictions[["p_pro", "p_contra"]].to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Prediction CSV contains missing or non-finite model scores.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Expected p_pro and p_contra to be probabilities in [0, 1].")

    speech_ids = pd.read_csv(
        args.metadata, usecols=["candidate_id", "speech_id"]
    )
    data = predictions.merge(
        speech_ids, on="candidate_id", how="left", validate="one_to_one"
    )
    if data["speech_id"].isna().any():
        missing_count = int(data["speech_id"].isna().sum())
        raise ValueError(
            f"{missing_count} prediction rows did not match a speech_id in the metadata."
        )

    data["score_diff"] = data["p_pro"] - data["p_contra"]
    rng = np.random.default_rng(args.seed)
    rows = []
    for stance in STANCES:
        stance_data = data[data["stance_3"] == stance]
        subset = stance_data[stance_data["tone"].isin([NEGATIVE, POSITIVE])].copy()
        if subset.empty:
            raise ValueError(f"No negative/positive tone rows found for stance {stance}.")

        subset["n_negative"] = (subset["tone"] == NEGATIVE).astype(int)
        subset["sum_negative"] = np.where(
            subset["tone"] == NEGATIVE, subset["score_diff"], 0.0
        )
        subset["n_positive"] = (subset["tone"] == POSITIVE).astype(int)
        subset["sum_positive"] = np.where(
            subset["tone"] == POSITIVE, subset["score_diff"], 0.0
        )
        clusters = subset.groupby("speech_id", sort=False)[
            ["n_negative", "sum_negative", "n_positive", "sum_positive"]
        ].sum().to_numpy(dtype=float)

        negative_n = int(clusters[:, 0].sum())
        positive_n = int(clusters[:, 2].sum())
        if negative_n == 0 or positive_n == 0:
            raise ValueError(
                f"Stance {stance} needs at least one negative- and one positive-tone text."
            )

        mean_negative = clusters[:, 1].sum() / negative_n
        mean_positive = clusters[:, 3].sum() / positive_n
        ci_low, ci_high = bootstrap_difference(
            clusters, args.bootstrap_reps, rng
        )
        rows.append({
            "stance": stance,
            "n_stance_all_tones": len(stance_data),
            "n_other_tones_excluded": len(stance_data) - len(subset),
            "n_negative": negative_n,
            "n_positive": positive_n,
            "speech_clusters": len(clusters),
            "speeches_negative": int(
                subset.loc[subset["tone"] == NEGATIVE, "speech_id"].nunique()
            ),
            "speeches_positive": int(
                subset.loc[subset["tone"] == POSITIVE, "speech_id"].nunique()
            ),
            "mean_score_negative": mean_negative,
            "mean_score_positive": mean_positive,
            "negative_minus_positive": mean_negative - mean_positive,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "bootstrap_reps": args.bootstrap_reps,
            "seed": args.seed,
        })

    results = pd.DataFrame(rows)
    results.insert(0, "prediction_file", str(args.predictions))
    results.insert(1, "input_rows", len(data))
    split_counts = data["split"].value_counts().to_dict()
    for split in ("train", "dev", "test"):
        results[f"input_{split}_rows"] = int(split_counts.get(split, 0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False))
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
