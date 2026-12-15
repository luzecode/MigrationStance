r"""Evaluate an untuned generic NLI model on the stance dataset.

To run the baseline on the whole dataset using CUDA:

.\.venv-labelstudio\Scripts\python.exe .\src\NLI-Models\02_evaluate_nli_baseline.py `
  --input ".\data\nli\nli_dataset.csv" `
  --output ".\data\nli\nli_baseline_full_results.json" `
  --predictions ".\data\nli\nli_baseline_full_predictions.csv" `
  --device cuda
"""

import pandas as pd

from nli_common import arg_parser, load_model, predict_probs, save_results


MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
LABELS = ("entailment", "neutral", "contradiction")


def main():
    args = arg_parser("Evaluate the untuned generic mDeBERTa NLI model.", "nli_baseline").parse_args()
    data = pd.read_csv(args.input)
    tokenizer, model, device = load_model(MODEL_NAME, args.device)

    probs = predict_probs(tokenizer, model, device, data["premise"].tolist(), data["hypothesis"].tolist())
    data["predicted_nli_label"] = [model.config.id2label[i] for i in probs.argmax(dim=-1).tolist()]

    save_results(args, data, data["nli_label"], data["predicted_nli_label"], LABELS, device,
                 model=MODEL_NAME)


if __name__ == "__main__":
    main()
