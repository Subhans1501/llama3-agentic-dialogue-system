"""Download the raw DailyDialog dataset parquet splits from Hugging Face."""

from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_daily_dialog(target_dir: Path = RAW_DATA_DIR) -> Path:
    """Download DailyDialog parquet files into data/raw/."""
    target_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading DeepPavlov/daily_dialog dataset...")
    snapshot_download(
        repo_id="DeepPavlov/daily_dialog",
        repo_type="dataset",
        local_dir=str(target_dir),
        allow_patterns=["data/*"],
    )

    nested_data_dir = target_dir / "data"
    if nested_data_dir.exists():
        print("Flattening nested data directory...")
        for item in nested_data_dir.iterdir():
            destination = target_dir / item.name
            if destination.exists():
                destination.unlink()
            shutil.move(str(item), str(destination))
        nested_data_dir.rmdir()

    print(f"Dataset download complete: {target_dir}")
    return target_dir


if __name__ == "__main__":
    download_daily_dialog()
