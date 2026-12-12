"""Download the quantized Llama-3 GGUF model weights from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO_ID = "subhan1501/My-Agent-Brain"
DEFAULT_FILENAME = "Llama3-Agent-Q4_K_M.gguf"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models"


def download_model(
    repo_id: str = DEFAULT_REPO_ID,
    filename: str = DEFAULT_FILENAME,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    force: bool = False,
) -> Path:
    """Download the GGUF model file into the local models directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / filename

    if target_path.exists() and not force:
        print(f"Model already exists at: {target_path}")
        return target_path

    print(f"Downloading '{filename}' from Hugging Face ({repo_id})...")
    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(output_dir),
    )
    print(f"Download complete: {downloaded_path}")
    return Path(downloaded_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the quantized Llama-3 GGUF model from Hugging Face."
    )
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID, help="Hugging Face model repo ID.")
    parser.add_argument("--filename", default=DEFAULT_FILENAME, help="GGUF filename in the repo.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Local directory to save the GGUF file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the file already exists locally.",
    )
    args = parser.parse_args()
    download_model(
        repo_id=args.repo_id,
        filename=args.filename,
        output_dir=args.output_dir,
        force=args.force,
    )


if __name__ == "__main__":
    main()
