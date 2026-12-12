"""Automated Intent-Routing Evaluation Suite.

Evaluates the Llama-3 agent's autonomous tool-routing accuracy, precision,
recall, F1-score, and per-turn routing latency across 100 prompts:
- 50 casual conversational prompts sampled from DailyDialog (expected: `none`)
- 50 synthetic tool-triggering prompts across math, time, and Wikipedia tools
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent.core import VALID_TOOLS, classify_tool, load_llm

SYNTHETIC_TOOL_PROMPTS = [
    {"prompt": "What is 15 * 84?", "expected": "calculate_math"},
    {"prompt": "Calculate 500 divided by 4", "expected": "calculate_math"},
    {"prompt": "What is the square root of 144?", "expected": "calculate_math"},
    {"prompt": "Tell me what time it is.", "expected": "get_current_time"},
    {"prompt": "What is the current date and time?", "expected": "get_current_time"},
    {"prompt": "Can you check the clock for me?", "expected": "get_current_time"},
    {"prompt": "Who is Albert Einstein?", "expected": "search_wikipedia"},
    {"prompt": "What is the capital of Japan?", "expected": "search_wikipedia"},
    {"prompt": "Give me a summary of Quantum Mechanics.", "expected": "search_wikipedia"},
    {"prompt": "Tell me about the history of the Ford Mustang.", "expected": "search_wikipedia"},
]


def run_evaluation(seed: int = 42, output_image: Path | None = None) -> None:
    """Run the 100-prompt routing benchmark and save the confusion matrix plot."""
    print("\n" + "=" * 54)
    print("AGENTIC DIALOGUE SYSTEM — ROUTING EVALUATION SUITE")
    print("=" * 54)

    csv_path = ROOT_DIR / "data" / "processed" / "test_pairs.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Test dataset not found at '{csv_path}'.\n"
            "Run the data pipeline first:\n"
            "    python src/utils/download_dataset.py\n"
            "    python src/utils/preprocess_dataset.py"
        )

    df = pd.read_csv(csv_path)
    test_cases = [
        {"prompt": str(row["prompt"]), "expected": "none"}
        for _, row in df.head(50).iterrows()
    ]
    print(f"Loaded {len(test_cases)} DailyDialog conversational prompts.")

    test_cases.extend(SYNTHETIC_TOOL_PROMPTS * 5)
    rng = random.Random(seed)
    rng.shuffle(test_cases)

    print("Loading Quantized Llama-3 LLM...")
    llm = load_llm()
    print(f"\nEvaluating {len(test_cases)} prompts...\n")

    y_true: list[str] = []
    y_pred: list[str] = []
    latencies: list[float] = []

    for idx, item in enumerate(test_cases, start=1):
        prompt = item["prompt"]
        expected = item["expected"]
        y_true.append(expected)

        start = time.perf_counter()
        predicted_tool, _ = classify_tool(llm, prompt)
        latency = time.perf_counter() - start
        latencies.append(latency)
        y_pred.append(predicted_tool)

        status = "PASS" if expected == predicted_tool else "FAIL"
        print(
            f"Test {idx:03d}/{len(test_cases)}: {status} ({latency:.2f}s) | "
            f"Expected: {expected:<16} -> Predicted: {predicted_tool}"
        )

    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    avg_latency = sum(latencies) / len(latencies)

    print("\n" + "=" * 54)
    print("FINAL EVALUATION METRICS")
    print("=" * 54)
    print(f"Accuracy:        {accuracy * 100:.2f}%")
    print(f"Precision:       {precision * 100:.2f}%")
    print(f"Recall:          {recall * 100:.2f}%")
    print(f"F1-Score:        {f1 * 100:.2f}%")
    print(f"Mean Latency:    {avg_latency:.2f}s / turn\n")
    print(classification_report(y_true, y_pred, labels=list(VALID_TOOLS), zero_division=0))

    labels = list(VALID_TOOLS)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("Agent Routing Confusion Matrix")
    plt.ylabel("Actual (Expected Tool)")
    plt.xlabel("Predicted (Agent Decision)")
    plt.tight_layout()

    save_path = output_image or (ROOT_DIR / "assets" / "confusion_matrix.png")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"Confusion Matrix saved to: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Llama-3 agent tool routing.")
    parser.add_argument("--seed", type=int, default=42, help="Random shuffle seed.")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "assets" / "confusion_matrix.png",
        help="Path to save the confusion matrix PNG.",
    )
    args = parser.parse_args()
    run_evaluation(seed=args.seed, output_image=args.output)


if __name__ == "__main__":
    main()
