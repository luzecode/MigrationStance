"""Summarize model misclassifications by actual stance, predicted stance, and tone."""

import argparse
from pathlib import Path

import pandas as pd


PREDICTED_STANCE = {
    "entailment": "pro",
    "neutral": "neutral",
    "contradiction": "contra",
    "not_entailment": "contra_or_neutral",
}


def error_rates(data, by):
    return data.groupby(by, dropna=False)["misclassified"].agg(
        total_samples="size", misclassified_count="sum", misclassification_rate="mean"
    ).reset_index()


def main():
    parser = argparse.ArgumentParser(description="Count model misclassifications by tone and stance.")
    parser.add_argument("--input", type=Path, required=True,
                        help="Prediction CSV with nli_label, predicted_nli_label, stance_3, and tone.")
    parser.add_argument("--output-prefix", type=Path,
                        help="Prefix for the output CSV files (default: <input>_tone_errors).")
    parser.add_argument("--binary", action="store_true",
                        help="Use for the binary Political DEBATE model (entailment vs. not_entailment).")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    actual = data["nli_label"].str.strip().str.lower()
    predicted = data["predicted_nli_label"].str.strip().str.lower()
    if args.binary:
        actual = actual.where(actual.eq("entailment"), "not_entailment")
    data["misclassified"] = predicted.ne(actual)
    data["actual_stance"] = data["stance_3"]
    data["predicted_stance"] = predicted.map(PREDICTED_STANCE)

    by_tone = error_rates(data, "tone")
    by_tone.insert(0, "stance_3", "all")
    summary = pd.concat([error_rates(data, ["stance_3", "tone"]), by_tone], ignore_index=True)
    breakdown = error_rates(data, ["actual_stance", "predicted_stance", "tone"])

    prefix = args.output_prefix or args.input.with_name(args.input.stem + "_tone_errors")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    outputs = {
        "summary": summary,
        "misclassified": data[data["misclassified"]],
        "stance_tone_breakdown": breakdown,
    }
    for name, table in outputs.items():
        path = prefix.with_name(f"{prefix.name}_{name}.csv")
        table.to_csv(path, index=False)
        print(f"Saved {path}")

    print(summary.to_string(index=False))
    print("\nActual stance, predicted stance, and tone:")
    print(breakdown.to_string(index=False))


if __name__ == "__main__":
    main()
