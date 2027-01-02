"""Compare tone rewrites with their original and same-tone paraphrase control.

From the repository root, run:
    .\.venv-labelstudio\Scripts\python.exe .\src\augmentation\03_measure_counterfactual_tone_effect.py

The default pilot inputs are train-split rewrites and full-corpus original
predictions, so their results are exploratory. For a held-out evaluation,
pass predictions for held-out rewrites and their matching original texts.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REWRITES = ROOT / "data" / "augmentation" / "rewrites_pilot_2hyp_predictions.csv"
DEFAULT_ORIGINALS = ROOT / "data" / "nli" / "nli_political_debate_2hyp_full_predictions.csv"
DEFAULT_METADATA = ROOT / "data" / "processed" / "main_dataset.csv"
DEFAULT_OUTPUT_PREFIX = ROOT / "data" / "augmentation" / "rewrites_pilot_2hyp_counterfactual"
TONES = ("negativ", "neutral", "positiv")
ORIGINAL_TONES = (*TONES, "gemischt")
STANCES = ("contra", "neutral", "pro")


def as_bool(series):
    if pd.api.types.is_bool_dtype(series):
        return series
    values = series.astype(str).str.strip().str.lower()
    mapped = values.map({"true": True, "false": False})
    if mapped.isna().any():
        raise ValueError("is_paraphrase must contain only True or False.")
    return mapped


def predicted_stance(data, threshold):
    winner = np.where(data["p_pro"] >= data["p_contra"], "pro", "contra")
    above_threshold = data[["p_pro", "p_contra"]].max(axis=1) >= threshold
    return pd.Series(
        np.where(above_threshold, winner, "neutral"),
        index=data.index,
    )


def cluster_bootstrap_mean(data, value_column, repetitions, rng):
    clusters = data.groupby("speech_id", sort=False)[value_column].agg(
        total="sum", count="size"
    ).to_numpy(dtype=float)
    if len(clusters) == 0:
        raise ValueError("Cannot bootstrap an empty group.")

    estimates = np.empty(repetitions)
    for repetition in range(repetitions):
        sample = clusters[rng.integers(0, len(clusters), size=len(clusters))]
        estimates[repetition] = sample[:, 0].sum() / sample[:, 1].sum()
    return np.quantile(estimates, [0.025, 0.975])


def summarize_metric(data, metric, value_column, class_change_column,
                     repetitions, rng, threshold):
    rows = []
    for stance in ("all", *STANCES):
        stance_data = data if stance == "all" else data[data["stance_3"] == stance]
        for tone in TONES:
            group = stance_data[stance_data["target_tone"] == tone]
            if group.empty:
                continue
            ci_low, ci_high = cluster_bootstrap_mean(
                group, value_column, repetitions, rng
            )
            rows.append({
                "metric": metric,
                "stance": stance,
                "target_tone": tone,
                "n_pairs": len(group),
                "speech_clusters": group["speech_id"].nunique(),
                "mean_score_change": group[value_column].mean(),
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "class_change_count": int(group[class_change_column].sum()),
                "class_change_rate": group[class_change_column].mean(),
                "class_threshold": threshold,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Measure paired score shifts for generated tone rewrites."
    )
    parser.add_argument("--rewrites", type=Path, default=DEFAULT_REWRITES,
                        help="Predictions for generated variants.")
    parser.add_argument("--original-predictions", type=Path, default=DEFAULT_ORIGINALS,
                        help="Predictions for the unchanged original texts.")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA,
                        help="Dataset containing candidate_id and speech_id.")
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Threshold for secondary predicted-class change rates.")
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()

    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be at least 1")

    rewrites = pd.read_csv(args.rewrites)
    required_rewrites = {
        "candidate_id", "stance_3", "original_tone", "target_tone",
        "is_paraphrase", "p_pro", "p_contra",
    }
    missing = required_rewrites.difference(rewrites.columns)
    if missing:
        raise ValueError(f"Rewrite predictions are missing columns: {sorted(missing)}")
    if rewrites["candidate_id"].isna().any():
        raise ValueError("Rewrite predictions contain missing candidate_id values.")
    if rewrites.duplicated(["candidate_id", "target_tone"]).any():
        raise ValueError("Each candidate_id must have only one prediction per target_tone.")
    rewrites["is_paraphrase"] = as_bool(rewrites["is_paraphrase"])
    if not set(rewrites["target_tone"]).issubset(TONES):
        raise ValueError(f"target_tone must contain only {TONES}.")
    if not set(rewrites["original_tone"]).issubset(ORIGINAL_TONES):
        raise ValueError(f"original_tone must contain only {ORIGINAL_TONES}.")
    if not rewrites.groupby("candidate_id")["stance_3"].nunique().eq(1).all():
        raise ValueError("Gold stance must be consistent across variants of a candidate.")

    target_sets = rewrites.groupby("candidate_id")["target_tone"].agg(set)
    if not target_sets.map(lambda tones: tones == set(TONES)).all():
        raise ValueError("Each candidate_id must have one rewrite for each of the three tones.")
    expected_control = rewrites["target_tone"].eq(rewrites["original_tone"])
    if not rewrites["is_paraphrase"].eq(expected_control).all():
        raise ValueError("The same-tone control must be the variant matching original_tone.")
    paraphrase_counts = rewrites.groupby("candidate_id")["is_paraphrase"].sum()
    original_tones = rewrites.groupby("candidate_id")["original_tone"].first()
    expected_counts = original_tones.isin(TONES).astype(int)
    if not paraphrase_counts.eq(expected_counts).all():
        raise ValueError(
            "Each non-mixed original must have one same-tone control; "
            "mixed-tone originals must not have one."
        )

    originals = pd.read_csv(args.original_predictions)
    required_originals = {
        "candidate_id", "stance_3", "tone", "p_pro", "p_contra",
    }
    missing = required_originals.difference(originals.columns)
    if missing:
        raise ValueError(f"Original predictions are missing columns: {sorted(missing)}")
    if originals["candidate_id"].isna().any() or originals["candidate_id"].duplicated().any():
        raise ValueError("Original predictions must have one non-missing row per candidate_id.")
    originals = originals.rename(columns={
        "stance_3": "original_stance",
        "tone": "observed_original_tone",
        "p_pro": "original_p_pro",
        "p_contra": "original_p_contra",
    })

    data = rewrites.merge(
        originals[
            ["candidate_id", "original_stance", "observed_original_tone",
             "original_p_pro", "original_p_contra"]
        ],
        on="candidate_id",
        how="left",
        validate="many_to_one",
    )
    if data["original_stance"].isna().any():
        missing_count = int(data["original_stance"].isna().sum())
        raise ValueError(f"{missing_count} rewrite rows have no matching original prediction.")
    if not data["stance_3"].eq(data["original_stance"]).all():
        raise ValueError("Gold stance differs between rewrite and original prediction files.")
    if not data["original_tone"].eq(data["observed_original_tone"]).all():
        raise ValueError("original_tone differs from the original prediction file's tone.")

    speech_ids = pd.read_csv(args.metadata, usecols=["candidate_id", "speech_id"])
    data = data.merge(
        speech_ids, on="candidate_id", how="left", validate="many_to_one"
    )
    if data["speech_id"].isna().any():
        missing_count = int(data["speech_id"].isna().sum())
        raise ValueError(f"{missing_count} rewrite rows have no matching speech_id.")

    score_columns = ["p_pro", "p_contra", "original_p_pro", "original_p_contra"]
    for column in score_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    scores = data[score_columns].to_numpy()
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("All model scores must be finite probabilities in [0, 1].")

    data["original_score"] = data["original_p_pro"] - data["original_p_contra"]
    data["rewrite_score"] = data["p_pro"] - data["p_contra"]
    data["delta_from_original"] = data["rewrite_score"] - data["original_score"]
    data["is_tone_flip"] = data["target_tone"] != data["original_tone"]
    original_scores = data[["original_p_pro", "original_p_contra"]].copy()
    original_scores.columns = ["p_pro", "p_contra"]
    data["original_prediction"] = predicted_stance(original_scores, args.threshold)
    data["rewrite_prediction"] = predicted_stance(data, args.threshold)
    data["class_changed_from_original"] = data["rewrite_prediction"].ne(
        data["original_prediction"]
    )

    control = data[data["is_paraphrase"]].set_index("candidate_id")
    control_score = control["rewrite_score"]
    control_prediction = control["rewrite_prediction"]
    data["control_score"] = data["candidate_id"].map(control_score)
    data["control_prediction"] = data["candidate_id"].map(control_prediction)
    data["delta_from_same_tone_control"] = data["rewrite_score"] - data["control_score"]
    data["class_changed_from_control"] = data["rewrite_prediction"].ne(
        data["control_prediction"]
    ).where(data["control_prediction"].notna())

    rng = np.random.default_rng(args.seed)
    summary_rows = summarize_metric(
        data, "rewrite_minus_original", "delta_from_original",
        "class_changed_from_original", args.bootstrap_reps, rng, args.threshold,
    )
    tone_flips = data[data["is_tone_flip"] & data["control_score"].notna()].copy()
    summary_rows.extend(summarize_metric(
        tone_flips, "tone_rewrite_minus_same_tone_control",
        "delta_from_same_tone_control", "class_changed_from_control",
        args.bootstrap_reps, rng, args.threshold,
    ))

    summary = pd.DataFrame(summary_rows)
    paired_columns = [
        "candidate_id", "speech_id", "stance_3", "original_tone", "target_tone",
        "is_paraphrase", "is_tone_flip", "original_score", "rewrite_score",
        "control_score", "delta_from_original", "delta_from_same_tone_control",
        "original_prediction", "rewrite_prediction", "control_prediction",
        "class_changed_from_original", "class_changed_from_control",
    ]
    paired = data[paired_columns].copy()
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_prefix.with_name(f"{args.output_prefix.name}_summary.csv")
    paired_path = args.output_prefix.with_name(f"{args.output_prefix.name}_pairs.csv")
    summary.to_csv(summary_path, index=False)
    paired.to_csv(paired_path, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved summary to {summary_path}")
    print(f"Saved paired rows to {paired_path}")


if __name__ == "__main__":
    main()
