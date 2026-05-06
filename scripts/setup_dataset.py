#!/usr/bin/env python3
"""
Dataset initialisation script.

Generates bottom clauses for all training examples (positive and negative)
using a two-phase BFS over background knowledge (no Aleph required).
This must be run once before training.

Usage:
    python scripts/setup_dataset.py --config configs/mutagen.yaml
    python scripts/setup_dataset.py --config configs/mutagen.yaml --force
    python scripts/setup_dataset.py --config configs/mutagen.yaml --depth 3
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from grail.bottom_clauses import get_bottom_clauses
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
    max_depth: int = 2,
    max_examples: int = None,
    sample_seed: int = 42,
    max_bk_facts: int = None,
    jobs: int = 1,
):
    """Generate bottom clauses for one set of examples and save as JSON."""
    logger = logging.getLogger("setup")
    logger.info(f"Generating bottom clauses for {label} examples…")

    results = get_bottom_clauses(
        bk_text,
        pos_text,
        neg_text,
        max_depth=max_depth,
        max_examples=max_examples,
        sample_seed=sample_seed,
        max_bk_facts=max_bk_facts,
        jobs=jobs,
    )
    keys = ["example", "head", "body"]
    cleaned = [{k: r[k] for k in keys} for r in results if "error" not in r]

    n_failed = len(results) - len(cleaned)
    if n_failed:
        logger.warning(f"{n_failed} examples had errors (skipped)")

    out_path.write_text(json.dumps(cleaned, indent=2))
    logger.info(f"  Saved {len(cleaned)} bottom clauses → {out_path}")
    return cleaned


def main():
    parser = argparse.ArgumentParser(description="GRAIL dataset setup: generate bottom clauses")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--force", action="store_true", help="Overwrite existing bottom clauses")
    parser.add_argument("--depth", type=int, default=2, help="BFS depth for context collection (default: 2)")
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Cap the number of examples to process (default: all)")
    parser.add_argument("--max-bk-facts", type=int, default=None,
                        help="Cap the number of background facts used (default: all)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling examples/BK (default: 42)")
    parser.add_argument("--jobs", type=int, default=0,
                        help="Parallel workers for bottom clause generation "
                             "(default: auto based on CPU count)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger("setup")

    if args.jobs <= 0:
        cpu_count = os.cpu_count() or 1
        args.jobs = max(1, min(8, cpu_count))
    if args.jobs > (os.cpu_count() or 1):
        logger.warning(
            f"jobs={args.jobs} exceeds CPU count "
            f"({os.cpu_count() or 1}); may oversubscribe"
        )

    config = ExperimentConfig.from_yaml(args.config)
    train_path = config.data.train_path
    model_path = config.data.model_path

    # Verify required input files (modes.pl is optional — not needed without Aleph)
    required = ["bk.pl", "pos.pl", "neg.pl"]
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

    # Read training files (modes.pl not needed — BC generator uses BFS, not Aleph)
    bk_text  = (train_path / "bk.pl").read_text()
    pos_text = (train_path / "pos.pl").read_text()
    neg_text = (train_path / "neg.pl").read_text()

    # Generate positive bottom clauses
    generate_and_save(
        bk_text=bk_text,
        pos_text=pos_text,
        neg_text=neg_text,
        out_path=pos_bc_path,
        label="positive",
        max_depth=args.depth,
        max_examples=args.max_examples,
        sample_seed=args.seed,
        max_bk_facts=args.max_bk_facts,
        jobs=args.jobs,
    )

    # Generate negative bottom clauses
    generate_and_save(
        bk_text=bk_text,
        pos_text=neg_text,
        neg_text=pos_text,
        out_path=neg_bc_path,
        label="negative",
        max_depth=args.depth,
        max_examples=args.max_examples,
        sample_seed=args.seed,
        max_bk_facts=args.max_bk_facts,
        jobs=args.jobs,
    )

    logger.info("Setup complete.")


if __name__ == "__main__":
    main()
