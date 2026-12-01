"""Utilities for downloading and processing Irish rent price data (RTB 2020-2025)."""

from irish_rent_prices.download import (
    DATA_DIR,
    DATASET_HANDLE,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    RAW_DATASET_DIR,
    download_dataset,
    list_dataset_files,
)


def main() -> None:
    """Download the dataset into data/raw/rtb-irish-rent-prices and print its local path."""
    from irish_rent_prices.download import main as download_main

    download_main()


__all__ = [
    "DATA_DIR",
    "DATASET_HANDLE",
    "PROCESSED_DATA_DIR",
    "PROJECT_ROOT",
    "RAW_DATA_DIR",
    "RAW_DATASET_DIR",
    "download_dataset",
    "list_dataset_files",
    "main",
]
