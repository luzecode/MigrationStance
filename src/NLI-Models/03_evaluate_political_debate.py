r"""Evaluate the untuned Political DEBATE model (Burnham et al.) on stance data.

The model is binary: entailment = pro, not_entailment = neutral or contra.

To run the DEBATE model on the whole dataset using CUDA:

.\.venv-labelstudio\Scripts\python.exe .\src\NLI-Models\03_evaluate_political_debate.py `
  --input ".\data\nli\nli_dataset.csv" `
  --output ".\data\nli\nli_political_debate_full_results.json" `
  --predictions ".\data\nli\nli_political_debate_full_predictions.csv" `
  --device cuda
"""

import pandas as pd

from nli_common import arg_parser, load_model, predict_probs, save_results


MODEL_NAME = "mlburnham/Political_DEBATE_large_v1.0"
LABELS = ("entailment", "not_entailment")


def main():
    args = arg_parser("Evaluate the untuned Political DEBATE model.", "nli_political_debate").parse_args()
    data = pd.read_csv(args.input)
    tokenizer, model, device = load_model(MODEL_NAME, args.device)

    probs = predict_probs(tokenizer, model, device, data["premise"].tolist(), data["hypothesis"].tolist())
    data["predicted_nli_label"] = [model.config.id2label[i] for i in probs.argmax(dim=-1).tolist()]

    actual = data["nli_label"].where(data["nli_label"].eq("entailment"), "not_entailment")
    save_results(args, data, actual, data["predicted_nli_label"], LABELS, device,
                 model=MODEL_NAME)


if __name__ == "__main__":
    main()
