"""Download the RTB Irish rent prices dataset (2020-2025) from Kaggle."""

from __future__ import annotations

import argparse
from pathlib import Path

import kagglehub

DATASET_HANDLE = "adamvakar/irish-rent-prices-2020-2025-rtb-official-data"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_DATASET_DIR = RAW_DATA_DIR / "rtb-irish-rent-prices"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


def list_dataset_files(data_dir: Path = RAW_DATASET_DIR) -> list[Path]:
    """Return sorted dataset files inside ``data_dir``, ignoring hidden paths."""
    if not data_dir.exists():
        return []
    return sorted(
        p
        for p in data_dir.rglob("*")
        if p.is_file()
        and not any(part.startswith(".") for part in p.relative_to(data_dir).parts)
    )


def download_dataset(
    force: bool = False,
    output_dir: Path = RAW_DATASET_DIR,
) -> Path:
    """Download the Kaggle dataset directly into ``output_dir`` and return its path."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    path = kagglehub.dataset_download(
        DATASET_HANDLE,
        force_download=force,
        output_dir=str(output_dir),
    )
    return Path(path)


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint to download the dataset and print available files."""
    parser = argparse.ArgumentParser(
        description="Download Irish Rent Prices (2020-2025 RTB Official Data) via kagglehub."
    )
    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Force re-download even if files already exist locally.",
    )
    args = parser.parse_args(argv)

    path = download_dataset(force=args.force)
    print(f"Path to dataset files: {path}")

    files = list_dataset_files(path)
    if not files:
        print("No dataset files found in output directory.")
        return

    print(f"Found {len(files)} file(s):")
    for file_path in files:
        rel_path = file_path.relative_to(path)
        size_str = _format_size(file_path.stat().st_size)
        print(f"  - {rel_path} ({size_str})")


if __name__ == "__main__":
    main()
