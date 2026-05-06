#!/usr/bin/env python3
"""
Generate auxiliary predicate library for a GRAIL dataset.

Uses an LLM to propose Prolog predicates that precompute useful relational
features (cardinality, set overlap, existence, path-based) over the background
knowledge.  Each predicate is validated for syntax correctness and (optionally)
runtime correctness before inclusion.

Usage:
    # Generate library using config defaults
    python scripts/generate_library.py --config configs/mutagen.yaml

    # Skip runtime validation (faster, less safe)
    python scripts/generate_library.py --config configs/mutagen.yaml --no-runtime-check

    # Custom timeout for grounding queries
    python scripts/generate_library.py --config configs/mutagen.yaml --timeout 30

Workflow:
    1. python scripts/setup_dataset.py --config configs/mutagen.yaml
    2. python scripts/generate_library.py --config configs/mutagen.yaml   # <-- this script
    3. python scripts/train.py --config configs/mutagen.yaml              # uses library
    3b. python scripts/train.py --config configs/mutagen.yaml --no-library  # without library
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from grail.config import ExperimentConfig
from grail.library import generate_library, save_library


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=getattr(logging, level.upper()),
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(description="Generate auxiliary predicate library")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--no-runtime-check", action="store_true",
        help="Skip runtime validation (only check syntax)",
    )
    parser.add_argument(
        "--timeout", type=int, default=10,
        help="Timeout in seconds for each grounding query (default: 10)",
    )
    parser.add_argument(
        "--library-tag", default=None,
        help=(
            "Optional suffix for library filenames; writes to "
            "lib.<tag>.json / lib.<tag>.pl instead of lib.json / lib.pl. "
            "Use this to keep per-LLM libraries side by side."
        ),
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger("generate_library")

    config = ExperimentConfig.from_yaml(args.config)

    # Paths
    bk_path = config.data.train_path / "bk.pl"
    model_path = config.data.model_path
    model_path.mkdir(parents=True, exist_ok=True)
    if args.library_tag:
        lib_json_path = model_path / f"lib.{args.library_tag}.json"
        lib_pl_path   = model_path / f"lib.{args.library_tag}.pl"
    else:
        lib_json_path = model_path / "lib.json"
        lib_pl_path   = model_path / "lib.pl"

    if not bk_path.exists():
        logger.error(f"Background knowledge not found: {bk_path}")
        sys.exit(1)

    # Load domain description
    desc = Path(config.data.desc_file).read_text()

    # Load library prompt template
    template_path = Path(config.llm.library_prompt_template_file)
    if not template_path.exists():
        logger.error(f"Library prompt template not found: {template_path}")
        sys.exit(1)
    prompt_template = template_path.read_text()

    logger.info(f"Generating library for {config.data.name} (target: {config.data.target})")
    logger.info(f"Provider: {config.llm.provider}, Model: {config.llm.model}")
    logger.info(f"Runtime check: {not args.no_runtime_check}, Timeout: {args.timeout}s")

    # Generate
    prompt_log_dir = model_path / "llm_prompts"
    predicates = generate_library(
        bk_path=bk_path,
        desc=desc,
        target=config.data.target,
        prompt_template=prompt_template,
        llm_config=config.llm,
        runtime_check=not args.no_runtime_check,
        timeout_seconds=args.timeout,
        prompt_log_dir=prompt_log_dir,
    )

    if not predicates:
        logger.error("No valid predicates generated. Try again or adjust the domain description.")
        sys.exit(1)

    # Save
    save_library(predicates, lib_json_path, lib_pl_path)
    logger.info(f"Done. {len(predicates)} predicates saved to {lib_json_path}")

    # Print summary
    for p in predicates:
        logger.info(f"  {p['signature']:30s}  [{p['feature_type']}]  {p['explanation']}")


if __name__ == "__main__":
    main()
