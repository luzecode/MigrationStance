"""Create a deterministic validation import for independent annotators."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "processed" / "main_dataset.csv"
OUTPUT_DIR = ROOT / "data" / "labelstudio_batches" / "validation"
SEED = 20261105
MAIN_COUNTS = {
    "pro_allgemein": 35,
    "pro_massnahme": 40,
    "contra_allgemein": 35,
    "contra_massnahme": 40,
    "neutral": 50,
}


def select_stratified(frame, counts, rng):
    """Per stance label, shuffle and pick round-robin across Label Studio projects."""
    selected = []
    for label, count in counts.items():
        candidates = frame[frame["stance"].map(str).str.strip().str.casefold() == label]
        candidates = candidates.sort_values("labelstudio_task_id")
        candidates = candidates.iloc[rng.permutation(len(candidates))]
        if len(candidates) < count:
            raise ValueError(f"Not enough rows for stance {label}: need {count}")
        project = candidates["labelstudio_project"].fillna("unknown")
        project_order = project.map({p: i for i, p in enumerate(project.unique())})
        round_number = candidates.groupby(project).cumcount()
        order = pd.DataFrame({"round": round_number, "project": project_order}).sort_values(
            ["round", "project"], kind="stable"
        )
        selected.append(candidates.loc[order.index[:count]])
    return pd.concat(selected)


def main():
    rng = np.random.default_rng(SEED)
    frame = pd.read_csv(INPUT).sort_values("labelstudio_task_id").reset_index(drop=True)
    main = select_stratified(frame, MAIN_COUNTS, rng)
    main = main.iloc[rng.permutation(len(main))].reset_index(drop=True)

    main.insert(0, "code", [f"V{i:03d}" for i in range(1, len(main) + 1)])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [{"data": row} for row in main[["text", "code", "candidate_id"]].to_dict("records")]
    (OUTPUT_DIR / "import_main.json").write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    key = main[["code", "labelstudio_task_id", "labelstudio_project", "stance", "stance_3", "tone", "confidence", "party"]]
    key = key.rename(columns={"labelstudio_task_id": "id", "labelstudio_project": "project"})
    key.to_csv(OUTPUT_DIR / "PRIVATE_key.csv", index=False)
    print("validation distribution:")
    print(pd.crosstab(main["stance"], main["labelstudio_project"]).to_string())
    print(f"Wrote {len(main):,} validation items.")


if __name__ == "__main__":
    main()
