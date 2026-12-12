"""Preprocess raw DailyDialog parquet splits into prompt-response CSV pairs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def extract_prompt_response_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten multi-turn dialogues into consecutive (prompt, response) pairs."""
    prompts: list[str] = []
    responses: list[str] = []

    for dialog in df["dialog"]:
        if len(dialog) > 1:
            for idx in range(len(dialog) - 1):
                prompts.append(str(dialog[idx]).strip())
                responses.append(str(dialog[idx + 1]).strip())

    return pd.DataFrame({"prompt": prompts, "response": responses})


def preprocess_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> None:
    """Load raw parquet files and export flattened CSV splits."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": "train-00000-of-00001.parquet",
        "val": "validation-00000-of-00001.parquet",
        "test": "test-00000-of-00001.parquet",
    }

    for split_name, filename in splits.items():
        parquet_path = raw_dir / filename
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Raw split not found at '{parquet_path}'. "
                "Run `python src/utils/download_dataset.py` first."
            )
        raw_df = pd.read_parquet(parquet_path)
        pairs_df = extract_prompt_response_pairs(raw_df)
        out_path = processed_dir / f"{split_name}_pairs.csv"
        pairs_df.to_csv(out_path, index=False)
        print(f"Saved {len(pairs_df):,} {split_name} pairs -> {out_path}")

    print("Data preprocessing complete.")


if __name__ == "__main__":
    preprocess_dataset()
