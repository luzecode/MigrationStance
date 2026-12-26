"""Compare NLI error rates when tone aligns with stance and when it does not.

Aligned: pro + negativ, contra + positiv (typical discourse).
Misaligned: pro + positiv, contra + negativ.
Neutral stance and neutral tone are left out.

Uses the full-dataset predictions (both models are untuned, so no leakage).
Main tone version treats gemischt as neutral (mixed texts have no single
tone direction, so they are left out); merging gemischt into negativ is
reported as a sensitivity check.
"""

from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "nli"
OUTPUT = ROOT / "data" / "results" / "tone_bias.csv"
# prediction file -> whether the model is binary (entailment / not_entailment)
MODELS = {
    "nli_baseline_full_predictions.csv": False,
    "nli_political_debate_full_predictions.csv": True,
}
TONE_VERSIONS = {
    "gemischt->neutral": {"gemischt": "neutral"},
    "gemischt->negativ": {"gemischt": "negativ"},
}
ALIGNMENT = {
    ("pro", "negativ"): "aligned",
    ("contra", "positiv"): "aligned",
    ("pro", "positiv"): "misaligned",
    ("contra", "negativ"): "misaligned",
}


def tone_bias(data, model, tone_version):
    rows = []
    for stance in ["pro", "contra"]:
        subset = data[data["stance_3"] == stance]
        aligned = subset.loc[subset["alignment"] == "aligned", "error"]
        misaligned = subset.loc[subset["alignment"] == "misaligned", "error"]
        table = [
            [aligned.sum(), len(aligned) - aligned.sum()],
            [misaligned.sum(), len(misaligned) - misaligned.sum()],
        ]
        rows.append({
            "model": model,
            "tone_version": tone_version,
            "stance": stance,
            "n_aligned": len(aligned),
            "error_aligned": aligned.mean(),
            "n_misaligned": len(misaligned),
            "error_misaligned": misaligned.mean(),
            "difference": misaligned.mean() - aligned.mean(),
            "p_value": fisher_exact(table).pvalue,
        })
    # Average over stances, so the stance mix of the groups does not drive the result.
    rows.append({
        "model": model,
        "tone_version": tone_version,
        "stance": "mean",
        "difference": sum(row["difference"] for row in rows) / 2,
    })
    return rows


def main():
    rows = []
    for file, binary in MODELS.items():
        if not (DATA / file).exists():
            print(f"Skipping {file}: run the evaluation script first.")
            continue
        data = pd.read_csv(DATA / file)
        gold = data["nli_label"]
        if binary:
            gold = gold.where(gold.eq("entailment"), "not_entailment")
        data["error"] = data["predicted_nli_label"] != gold
        for tone_version, merge in TONE_VERSIONS.items():
            tone = data["tone"].replace(merge)
            data["alignment"] = [ALIGNMENT.get(pair) for pair in zip(data["stance_3"], tone)]
            rows.extend(tone_bias(data, file.removesuffix("_full_predictions.csv"), tone_version))

    results = pd.DataFrame(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT, index=False)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
