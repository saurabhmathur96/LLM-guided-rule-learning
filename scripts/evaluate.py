#!/usr/bin/env python3
"""
GRAIL evaluation script.

Evaluates a trained model on the test set, printing cumulative metrics at
each iteration (i.e., using rules 1..k for k = 1, 2, …, T).  This mirrors
the incremental evaluation used in BoostSRL and RFGB papers.

Outputs a JSON file with per-iteration metrics and a summary table to stdout.

Usage:
    python scripts/evaluate.py --config configs/mutagen.yaml
    python scripts/evaluate.py --config configs/mutagen.yaml --split train
    python scripts/evaluate.py --config configs/mutagen.yaml --rules-path path/to/rules.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from grail.boosting import GRAIL
from grail.config import ExperimentConfig
from grail.evaluator import RuleEvaluator, parse_facts
from grail.metrics import compute_metrics


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=getattr(logging, level.upper()),
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(description="GRAIL Evaluation")
    parser.add_argument("--config",     required=True, help="Path to YAML config")
    parser.add_argument("--split",      default="test", choices=["test", "train"],
                        help="Which split to evaluate on")
    parser.add_argument("--rules-path", default=None,
                        help="Override path to rules.json (default: model_dir/rules.json)")
    parser.add_argument("--log-level",  default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger("evaluate")

    config = ExperimentConfig.from_yaml(args.config)

    # --- Locate rules ---
    rules_path = Path(args.rules_path) if args.rules_path else config.data.model_path / "rules.json"
    if not rules_path.exists():
        logger.error(f"No model found at {rules_path}. Run train.py first.")
        sys.exit(1)

    # --- Load evaluation data ---
    data_path = config.data.train_path if args.split == "train" else config.data.test_path
    pos  = parse_facts((data_path / "pos.pl").read_text())
    neg  = parse_facts((data_path / "neg.pl").read_text())
    bk   = parse_facts((data_path / "bk.pl").read_text())
    y    = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    examples = pos + neg

    evaluator = RuleEvaluator(bk)
    model = GRAIL.from_checkpoint(rules_path, config)
    n_rules = len(model.rules)

    logger.info(
        f"Evaluating {n_rules} rules on {args.split} split "
        f"({len(pos)} pos, {len(neg)} neg) | "
        f"F_0={model.F0:.4f}, lr={config.boosting.learning_rate}"
    )

    header = f"{'Iter':>4}  {'AUC-ROC':>8}  {'AUC-PR':>8}  {'LogLoss':>8}  Rule"
    print(header)
    print("─" * len(header))

    # Incrementally evaluate: rules 1..k for k=1..T
    all_rules = model.rules[:]
    model.rules = []
    results = []

    for i, rule in enumerate(all_rules):
        model.rules.append(rule)
        p = model.predict_proba(evaluator, examples)
        m = compute_metrics(y, p)
        m.update({"iteration": i + 1, "rule": rule["rule"]})
        results.append(m)

        print(
            f"{i+1:>4}  {m['auc_roc']:>8.4f}  {m['auc_pr']:>8.4f}  "
            f"{m['log_loss']:>8.4f}  {rule['rule']}"
        )

    # --- Save results ---
    out_dir = Path(config.output_dir) / config.data.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval_{args.split}.json"
    out_path.write_text(json.dumps(results, indent=2))
    logger.info(f"Results saved → {out_path}")

    # --- Print best achieved ---
    if results:
        best = max(results, key=lambda r: r["auc_roc"])
        print(f"\nBest AUC-ROC: {best['auc_roc']:.4f} at iteration {best['iteration']}")


if __name__ == "__main__":
    main()
