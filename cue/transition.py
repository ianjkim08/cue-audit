"""Exploratory 55 percent follow-up on the same six MiniLM blocks."""

import argparse
from pathlib import Path

from .transfer import SEEDS, run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, default=Path("transfer"))
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS)
    )
    args = parser.parse_args()
    args.encoder = "mini"
    args.rates = [55]
    run(args)
