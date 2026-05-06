#!/usr/bin/env python3
"""
GRAIL training script.

Runs the gradient boosting loop for a configured number of iterations,
checkpointing after each successful rule addition. Optionally evaluates
on the test set at each iteration.

Usage:
    # Basic training (50 iterations, no inline eval)
    python scripts/train.py --config configs/mutagen.yaml

    # Train 20 iterations and evaluate on test set after each
    python scripts/train.py --config configs/mutagen.yaml --iterations 20 --eval

    # Resume from existing checkpoint
    python scripts/train.py --config configs/mutagen.yaml --resume

    # Override learning rate from CLI
    python scripts/train.py --config configs/mutagen.yaml --lr 0.05
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from grail.boosting import GRAIL
from grail.config import ExperimentConfig
from grail.evaluator import RuleEvaluator, parse_facts
from grail.library import load_library, format_library_for_prompt
from grail.llm import LLMClient
from grail.metrics import compute_metrics


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=getattr(logging, level.upper()),
        datefmt="%H:%M:%S",
    )

def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="GRAIL Training")
    parser.add_argument("--config",     required=True,  help="Path to YAML config")
    parser.add_argument("--iterations", type=int,       help="Override max_iterations from config")
    parser.add_argument("--lr",         type=float,     help="Override learning_rate from config")
    parser.add_argument("--eval",       action="store_true", help="Evaluate on test set each iteration")
    parser.add_argument("--resume",     action="store_true", help="Resume from existing checkpoint")
    parser.add_argument("--no-library", action="store_true", help="Disable auxiliary predicate library even if lib.json exists")
    parser.add_argument(
        "--library-tag", default=None,
        help=(
            "Load per-LLM library from lib.<tag>.json / lib.<tag>.pl "
            "(instead of lib.json / lib.pl). Must match the tag used with "
            "scripts/generate_library.py."
        ),
    )
    parser.add_argument("--log-level",  default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger("train")

    # --- Load and patch config ---
    config = ExperimentConfig.from_yaml(args.config)
    if args.iterations is not None:
        config.boosting.max_iterations = args.iterations
    if args.lr is not None:
        config.boosting.learning_rate = args.lr

    set_global_seed(config.seed)
    logger.info(
        f"GRAIL | dataset={config.data.name} | "
        f"lr={config.boosting.learning_rate} | "
        f"init_log_odds={config.boosting.init_log_odds} | "
        f"n_candidates={config.boosting.n_candidates} | "
        f"sample_size={config.boosting.sample_size}"
    )

    # --- Paths ---
    model_path = config.data.model_path
    model_path.mkdir(parents=True, exist_ok=True)
    rules_path = model_path / "rules.json"
    out_dir = Path(config.output_dir) / config.data.name
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Snapshot config for reproducibility ---
    config.to_yaml(out_dir / "config_used.yaml")

    # --- Load training data ---
    train_path = config.data.train_path

    pos_bc_path = model_path / "pos_bc.json"
    neg_bc_path = model_path / "neg_bc.json"
    if not pos_bc_path.exists() or not neg_bc_path.exists():
        logger.error(
            "Bottom clauses not found. Run setup first:\n"
            f"  python scripts/setup_dataset.py --config {args.config}"
        )
        sys.exit(1)

    pos_bc = json.loads(pos_bc_path.read_text())
    neg_bc = json.loads(neg_bc_path.read_text())
    bc = pos_bc + neg_bc
    target_labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
    examples = [each["example"] for each in bc]
    domain_desc = Path(config.data.desc_file).read_text()

    # --- Load auxiliary predicate library (if available and not disabled) ---
    if args.library_tag:
        lib_json_path = model_path / f"lib.{args.library_tag}.json"
        lib_pl_path   = model_path / f"lib.{args.library_tag}.pl"
    else:
        lib_json_path = model_path / "lib.json"
        lib_pl_path   = model_path / "lib.pl"
    library_text = ""

    if not args.no_library and lib_json_path.exists() and lib_pl_path.exists():
        lib_predicates = load_library(lib_json_path)
        if lib_predicates:
            library_text = format_library_for_prompt(lib_predicates)
            logger.info(
                f"Library loaded: {len(lib_predicates)} auxiliary predicates "
                f"from {lib_json_path}"
            )
        else:
            lib_pl_path = None
            logger.info("Library file exists but is empty — skipping")
    else:
        lib_pl_path = None
        if args.no_library:
            logger.info("Library disabled via --no-library flag")
        else:
            logger.info("No auxiliary predicate library found — training without library")

    train_facts = parse_facts((train_path / "bk.pl").read_text())
    train_evaluator = RuleEvaluator(
        train_facts,
        library_path=str(lib_pl_path) if lib_pl_path else None,
    )

    # --- Load test data (if eval requested) ---
    test_evaluator = None
    test_labels = None
    test_examples = None
    if args.eval:
        test_path = config.data.test_path
        test_pos  = parse_facts((test_path / "pos.pl").read_text())
        test_neg  = parse_facts((test_path / "neg.pl").read_text())
        test_labels   = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
        test_examples = test_pos + test_neg
        test_facts    = parse_facts((test_path / "bk.pl").read_text())
        test_evaluator = RuleEvaluator(
            test_facts,
            library_path=str(lib_pl_path) if lib_pl_path else None,
        )
        logger.info(
            f"Test set: {len(test_pos)} positive, {len(test_neg)} negative examples"
        )

    # --- Initialise model ---
    llm_prompt_dir = out_dir / "llm_prompts"
    llm_client = LLMClient(config.llm, prompt_log_dir=llm_prompt_dir)
    model = GRAIL(config)

    if args.resume and rules_path.exists():
        model.load(rules_path)
        logger.info(f"Resumed: {len(model.rules)} rules already learned")
    else:
        model.fit_init(target_labels)

    # --- Boosting loop ---
    n_iter = config.boosting.max_iterations
    logger.info(f"Starting {n_iter} boosting iterations…")

    test_results = []
    skipped = 0

    for i in range(n_iter):
        logger.info(f"{'─' * 60}")
        rule = model.step(
            evaluator=train_evaluator,
            examples=examples,
            bc=bc,
            target_labels=target_labels,
            llm_client=llm_client,
            domain_desc=domain_desc,
            library_text=library_text,
        )

        if rule is None:
            skipped += 1
            logger.warning(f"Iteration {i + 1} produced no rule ({skipped} total skipped)")
            continue

        # Checkpoint after every successful iteration
        model.save(rules_path)

        # Optional test evaluation
        if args.eval and (len(model.rules) % config.eval_every == 0):
            p = model.predict_proba(test_evaluator, test_examples)
            m = compute_metrics(test_labels, p)
            m["iteration"] = len(model.rules)
            test_results.append(m)
            logger.info(
                f"[TEST] iter={len(model.rules):3d} | "
                f"AUC-ROC={m['auc_roc']:.4f} | "
                f"AUC-PR={m['auc_pr']:.4f} | "
                f"LogLoss={m['log_loss']:.4f}"
            )

    # --- Save results ---
    if test_results:
        results_path = out_dir / "train_metrics.json"
        results_path.write_text(json.dumps(test_results, indent=2))
        logger.info(f"Test metrics saved → {results_path}")

    logger.info(
        f"Training complete. {len(model.rules)} rules learned, {skipped} iterations skipped."
    )


if __name__ == "__main__":
    main()
