"""Shared helpers for the NLI model evaluation scripts (02, 03, 06)."""

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report, confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DATA = Path(__file__).resolve().parents[2] / "data" / "nli"


def arg_parser(description, prefix):
    """Common CLI: --input, --output, --predictions, --device."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input", type=Path, default=DATA / "nli_test.csv")
    parser.add_argument("--output", type=Path, default=DATA / f"{prefix}_results.json")
    parser.add_argument("--predictions", type=Path, default=DATA / f"{prefix}_predictions.csv")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser


def load_model(name, device):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation.")
    print(f"Using device: {device}")
    torch.manual_seed(20261105)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    return tokenizer, model, device


def predict_probs(tokenizer, model, device, premises, hypotheses):
    """Class probabilities, one row per premise/hypothesis pair (batches of 16)."""
    probs = []
    for start in range(0, len(premises), 16):
        encoded = tokenizer(
            premises[start:start + 16], hypotheses[start:start + 16],
            padding=True, truncation=True, max_length=512, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            probs.append(model(**encoded).logits.softmax(dim=-1).cpu())
    return torch.cat(probs)


def save_results(args, data, actual, predicted, labels, device, **info):
    """Write row-level predictions (CSV) and classification report (JSON)."""
    for path in (args.output, args.predictions):
        path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.predictions, index=False)
    results = {
        **info,
        "samples": len(data),
        "device": device,
        "labels": list(labels),
        "classification_report": classification_report(
            actual, predicted, labels=list(labels), zero_division=0, output_dict=True
        ),
        "confusion_matrix": {
            "labels": list(labels),
            "matrix": confusion_matrix(actual, predicted, labels=list(labels)).tolist(),
        },
    }
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
