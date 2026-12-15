r"""Three-class stance with the untuned Political DEBATE model via two hypotheses.

Each premise is scored against a restrictive (pro) and a liberal (contra)
hypothesis. The higher entailment probability wins if it reaches the
threshold; otherwise the prediction is neutral.

.\.venv-labelstudio\Scripts\python.exe .\src\NLI-Models\06_political_debate_two_hypotheses.py `
  --input ".\data\nli\nli_dataset.csv" `
  --output ".\data\nli\nli_political_debate_2hyp_full_results.json" `
  --predictions ".\data\nli\nli_political_debate_2hyp_full_predictions.csv" `
  --device cuda
"""

import numpy as np
import pandas as pd

from nli_common import arg_parser, load_model, predict_probs, save_results


MODEL_NAME = "mlburnham/Political_DEBATE_large_v1.0"
HYPOTHESES = {
    "pro": "Migration nach Deutschland soll reduziert oder restriktiver gehandhabt werden.",
    "contra": "Migration nach Deutschland soll erleichtert oder offener gehandhabt werden.",
}
LABELS = ("pro", "neutral", "contra")


def main():
    parser = arg_parser("Three-class stance with Political DEBATE and two hypotheses.",
                        "nli_political_debate_2hyp")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Minimum entailment probability for pro/contra; below is neutral.")
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    tokenizer, model, device = load_model(MODEL_NAME, args.device)

    entail = model.config.label2id["entailment"]
    premises = data["premise"].tolist()
    for stance, hypothesis in HYPOTHESES.items():
        probs = predict_probs(tokenizer, model, device, premises, [hypothesis] * len(premises))
        data[f"p_{stance}"] = probs[:, entail].tolist()

    winner = np.where(data["p_pro"] >= data["p_contra"], "pro", "contra")
    above = data[["p_pro", "p_contra"]].max(axis=1) >= args.threshold
    data["predicted_stance"] = np.where(above, winner, "neutral")

    save_results(args, data, data["stance_3"], data["predicted_stance"], LABELS, device,
                 model=MODEL_NAME, hypotheses=HYPOTHESES, threshold=args.threshold)


if __name__ == "__main__":
    main()
