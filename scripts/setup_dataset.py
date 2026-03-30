#!/usr/bin/env python3
"""
Dataset initialisation script.

Generates bottom clauses for all training examples (positive and negative)
using Aleph's saturation procedure and writes them to the model directory.
This must be run once before training.

Usage:
    python scripts/setup_dataset.py --config configs/mutagen.yaml
    python scripts/setup_dataset.py --config configs/mutagen.yaml --force
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from gen_bc import get_bottom_clauses
from grail.config import ExperimentConfig


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=getattr(logging, level.upper()),
        datefmt="%H:%M:%S",
    )


def generate_and_save(
    bk_text: str,
    pos_text: str,
    neg_text: str,
    out_path: Path,
    label: str,
):
    """
    Generate bottom clauses for one set of examples and save as JSON.

    For negative examples, we invoke Aleph with roles swapped (negatives as
    positives) so that sat() can derive their bottom clauses.
    """
    logger = logging.getLogger("setup")
    logger.info(f"Generating bottom clauses for {label} examples…")

    results = get_bottom_clauses(bk_text, pos_text, neg_text)
    keys = ["example", "head", "body"]
    cleaned = [{k: r[k] for k in keys} for r in results if "error" not in r]

    n_failed = len(results) - len(cleaned)
    if n_failed:
        logger.warning(f"{n_failed} examples failed saturation (skipped)")

    out_path.write_text(json.dumps(cleaned, indent=2))
    logger.info(f"  Saved {len(cleaned)} bottom clauses → {out_path}")
    return cleaned


def main():
    parser = argparse.ArgumentParser(description="GRAIL dataset setup: generate bottom clauses")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--force", action="store_true", help="Overwrite existing bottom clauses")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger("setup")

    config = ExperimentConfig.from_yaml(args.config)
    train_path = config.data.train_path
    model_path = config.data.model_path

    # Verify required input files
    required = ["bk.pl", "modes.pl", "pos.pl", "neg.pl"]
    for fname in required:
        p = train_path / fname
        if not p.exists():
            logger.error(f"Missing required file: {p}")
            sys.exit(1)

    model_path.mkdir(parents=True, exist_ok=True)

    pos_bc_path = model_path / "pos_bc.json"
    neg_bc_path = model_path / "neg_bc.json"

    if not args.force and pos_bc_path.exists() and neg_bc_path.exists():
        logger.info("Bottom clauses already exist. Use --force to regenerate.")
        return

    # Read training files
    bk_text   = (train_path / "bk.pl").read_text()
    modes_text = (train_path / "modes.pl").read_text()
    pos_text  = (train_path / "pos.pl").read_text()
    neg_text  = (train_path / "neg.pl").read_text()

    # Aleph requires background knowledge + mode declarations combined
    bkmodes_text = bk_text + "\n" + modes_text
    bkmodes_path = model_path / "bkmodes.pl"
    bkmodes_path.write_text(bkmodes_text)

    # Generate positive bottom clauses (standard ILP usage)
    generate_and_save(
        bk_text=bkmodes_text,
        pos_text=pos_text,
        neg_text=neg_text,
        out_path=pos_bc_path,
        label="positive",
    )

    # Generate negative bottom clauses (swap pos/neg for Aleph's sat())
    generate_and_save(
        bk_text=bkmodes_text,
        pos_text=neg_text,   # treat negatives as the "positive" set for saturation
        neg_text=pos_text,
        out_path=neg_bc_path,
        label="negative",
    )

    logger.info("Setup complete.")


if __name__ == "__main__":
    main()
