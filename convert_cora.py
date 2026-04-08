#!/usr/bin/env python3
"""
Convert the BoostSRL Cora dataset into the Aleph-style format used by this repo.

Expected input structure (downloaded Cora.zip):
    <source_dir>/
    ├── train/
    │   ├── train_bk.txt       (BoostSRL mode declarations - ignored, we have our own modes.pl)
    │   ├── train_facts.txt    (background knowledge facts)
    │   ├── train_pos.txt      (positive examples)
    │   └── train_neg.txt      (negative examples)
    └── test/
        ├── test_bk.txt
        ├── test_facts.txt
        ├── test_pos.txt
        └── test_neg.txt

Output structure (this repo):
    data/cora/
    ├── train/
    │   ├── bk.pl              (facts from train_facts.txt)
    │   ├── pos.pl             (positive examples from train_pos.txt)
    │   ├── neg.pl             (negative examples from train_neg.txt)
    │   └── modes.pl           (already exists)
    └── test/
        ├── bk.pl
        ├── pos.pl
        ├── neg.pl
        └── modes.pl           (already exists)

Usage:
    python convert_cora.py <path_to_downloaded_Cora_dir>

Example:
    python convert_cora.py ~/Downloads/Cora/Cora
"""

import argparse
import sys
from pathlib import Path


def clean_lines(text: str) -> str:
    """Strip blank lines and whitespace, keep only valid Prolog facts."""
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("//") and not line.startswith("%"):
            # Ensure each fact ends with a period
            if not line.endswith("."):
                line += "."
            lines.append(line)
    return "\n".join(lines) + "\n"


def convert_split(source_dir: Path, dest_dir: Path, split: str):
    """Convert one split (train or test) from BoostSRL format to Aleph format."""
    facts_file = source_dir / split / f"{split}_facts.txt"
    pos_file = source_dir / split / f"{split}_pos.txt"
    neg_file = source_dir / split / f"{split}_neg.txt"

    for f in [facts_file, pos_file, neg_file]:
        if not f.exists():
            print(f"ERROR: Expected file not found: {f}")
            sys.exit(1)

    dest_split = dest_dir / split

    # Write bk.pl from facts
    bk_text = clean_lines(facts_file.read_text())
    (dest_split / "bk.pl").write_text(bk_text)
    print(f"  {split}/bk.pl  <- {facts_file.name} ({bk_text.count(chr(10))} facts)")

    # Write pos.pl from positive examples
    pos_text = clean_lines(pos_file.read_text())
    (dest_split / "pos.pl").write_text(pos_text)
    print(f"  {split}/pos.pl <- {pos_file.name} ({pos_text.count(chr(10))} examples)")

    # Write neg.pl from negative examples
    neg_text = clean_lines(neg_file.read_text())
    (dest_split / "neg.pl").write_text(neg_text)
    print(f"  {split}/neg.pl <- {neg_file.name} ({neg_text.count(chr(10))} examples)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert BoostSRL Cora dataset to Aleph format for this repo."
    )
    parser.add_argument(
        "source_dir",
        type=Path,
        help="Path to the downloaded Cora directory (containing train/ and test/ subdirs)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "cora",
        help="Destination directory (default: data/cora/)",
    )
    args = parser.parse_args()

    source = args.source_dir.resolve()
    dest = args.dest.resolve()

    if not source.is_dir():
        print(f"ERROR: Source directory not found: {source}")
        sys.exit(1)

    # Verify source has train/ and test/
    for split in ["train", "test"]:
        if not (source / split).is_dir():
            print(f"ERROR: Expected {split}/ subdirectory in {source}")
            sys.exit(1)

    # Verify dest has modes.pl already
    for split in ["train", "test"]:
        modes = dest / split / "modes.pl"
        if not modes.exists():
            print(f"WARNING: {modes} not found, you may need to create it first.")

    print(f"Source: {source}")
    print(f"Dest:   {dest}")
    print()

    for split in ["train", "test"]:
        convert_split(source, dest, split)
        print()

    print("Done! Next steps:")
    print("  1. Run:  bash setup_learning.sh cora")
    print("  2. Run:  python learn.py cora")


if __name__ == "__main__":
    main()
