#!/usr/bin/env python3
"""
Unified baseline runner.

Runs one of the three baselines and writes results in the same JSON format
as scripts/evaluate.py, enabling direct comparison.

Usage:
    # Direct LLM (one LLM call per test example)
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline direct_llm

    # One-shot rule generation (single LLM call, LR weights)
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline one_shot

    # Random boosting ablation (same loop as GRAIL, no LLM)
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline random_boost --iterations 30

    # Uniform-sampling ablation (GRAIL with random example selection)
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline uniform_boost --iterations 30

    # Traditional ILP (Aleph-style sequential covering + beam search)
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline aleph_ilp
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline aleph_ilp --max-rules 20 --beam-width 5

    # BoostSRL (gradient boosting + depth-1 stump weak learner, no LLM)
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline boostsrl --iterations 30
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline boostsrl --iterations 30 --beam-width 5 --max-body-literals 3

    # BoostedRRT (gradient boosting + full Relational Regression Tree, Natarajan 2012)
    python scripts/run_baseline.py --config configs/kinship.yaml  --baseline boosted_rrt --iterations 15
    python scripts/run_baseline.py --config configs/mutagen.yaml  --baseline boosted_rrt --iterations 30 --tree-depth 3
    python scripts/run_baseline.py --config configs/uwcse.yaml    --baseline boosted_rrt --iterations 20 --tree-depth 2

    # AlphaILP-inspired (differentiable ILP: fixed clause pool + softmax attention + Adam)
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline alphailp
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline alphailp --pool-size 30 --beam-width 5 --epochs 1000

    # NeuralLP (differentiable chain-of-relations scoring, Yang et al. 2017)
    python scripts/run_baseline.py --config configs/mutagen.yaml --baseline neurallp
    python scripts/run_baseline.py --config configs/uwcse.yaml   --baseline neurallp --max-depth 3 --max-chains 300
    python scripts/run_baseline.py --config configs/kinship.yaml --baseline neurallp --max-depth 4 --max-chains 500

Output is written to:
    results/<dataset>/<baseline_name>.json

Each entry has the same schema as eval_test.json:
    {"iteration": int, "auc_roc": float, "auc_pr": float, "log_loss": float}

For direct_llm and one_shot (no iteration concept), a single entry is written
with "iteration": 0.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import random

sys.path.insert(0, str(Path(__file__).parent.parent))

from grail.config import ExperimentConfig
from grail.evaluator import RuleEvaluator, parse_facts
from grail.llm import LLMClient
from grail.metrics import compute_metrics
from baselines.direct_llm import DirectLLMBaseline
from baselines.one_shot import OneShotBaseline
from baselines.random_boost import RandomBoost
from baselines.aleph_ilp import AlephILP
from baselines.alphailp import AlphaILP
from baselines.boostsrl import BoostSRL, BoostedRRT
from baselines.neurallp import NeuralLP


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


# ---------------------------------------------------------------------------
# Per-baseline runners
# ---------------------------------------------------------------------------

def run_direct_llm(config: ExperimentConfig, args) -> list:
    """One LLM call per test example; no rules learned."""
    logger = logging.getLogger("direct_llm")

    # Load test data
    test_path = config.data.test_path
    test_pos  = parse_facts((test_path / "pos.pl").read_text())
    test_neg  = parse_facts((test_path / "neg.pl").read_text())
    test_bk   = parse_facts((test_path / "bk.pl").read_text())
    y_test    = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
    examples  = test_pos + test_neg

    # Read domain description to derive target description
    domain_desc = Path(config.data.desc_file).read_text()

    baseline = DirectLLMBaseline(
        llm_config=config.llm,
        domain_name=config.data.name,
        target_description=(
            f"the example satisfies predicate '{config.data.target}'"
        ),
    )

    logger.info(f"Running Direct LLM on {len(examples)} test examples…")
    proba = baseline.predict_proba(
        examples=examples,
        bk_facts=test_bk,
        max_retries=config.boosting.max_retries,
    )

    m = compute_metrics(y_test, proba)
    m["iteration"] = 0
    logger.info(
        f"AUC-ROC={m['auc_roc']:.4f} | AUC-PR={m['auc_pr']:.4f} | "
        f"LogLoss={m['log_loss']:.4f}"
    )
    return [m]


def run_one_shot(config: ExperimentConfig, args) -> list:
    """Single LLM call generates N rules; logistic regression weights."""
    logger = logging.getLogger("one_shot")

    # Load training data
    train_path  = config.data.train_path
    model_path  = config.data.model_path
    pos_bc      = json.loads((model_path / "pos_bc.json").read_text())
    neg_bc      = json.loads((model_path / "neg_bc.json").read_text())
    bc          = pos_bc + neg_bc
    target_labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
    examples    = [e["example"] for e in bc]
    domain_desc = Path(config.data.desc_file).read_text()
    train_facts = parse_facts((train_path / "bk.pl").read_text())
    train_eval  = RuleEvaluator(train_facts)

    # Test data
    test_path  = config.data.test_path
    test_pos   = parse_facts((test_path / "pos.pl").read_text())
    test_neg   = parse_facts((test_path / "neg.pl").read_text())
    test_facts = parse_facts((test_path / "bk.pl").read_text())
    y_test     = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
    test_examples = test_pos + test_neg
    test_eval  = RuleEvaluator(test_facts)

    out_dir = Path(config.output_dir) / config.data.name
    llm_prompt_dir = out_dir / "llm_prompts"
    llm_client = LLMClient(config.llm, prompt_log_dir=llm_prompt_dir)
    n_rules = args.n_rules or (config.boosting.n_candidates * 4)

    baseline = OneShotBaseline(config, n_rules=n_rules)
    baseline.fit(
        evaluator=train_eval,
        examples=examples,
        bc=bc,
        target_labels=target_labels,
        llm_client=llm_client,
        domain_desc=domain_desc,
    )

    proba = baseline.predict_proba(test_eval, test_examples)
    m = compute_metrics(y_test, proba)
    m["iteration"] = 0
    m["n_rules"] = len(baseline.rules)

    logger.info(
        f"AUC-ROC={m['auc_roc']:.4f} | AUC-PR={m['auc_pr']:.4f} | "
        f"LogLoss={m['log_loss']:.4f} | n_rules={m['n_rules']}"
    )

    # Save rule summary alongside metrics
    return [m], baseline.rule_summary()


def run_boosting_baseline(
    config: ExperimentConfig,
    args,
    use_llm: bool,
) -> list:
    """
    Shared runner for random_boost and uniform_boost.

    use_llm=False → RandomBoost (random literal sampling)
    use_llm=True  → GRAIL with uniform sampling (sampling_strategy="uniform")
    """
    logger = logging.getLogger("random_boost" if not use_llm else "uniform_boost")

    # Patch config for uniform sampling ablation
    if not use_llm:
        label = "random_boost"
    else:
        config.boosting.sampling_strategy = "uniform"
        label = "uniform_boost"

    np.random.seed(config.seed)

    # Load training data
    train_path  = config.data.train_path
    model_path  = config.data.model_path
    pos_bc      = json.loads((model_path / "pos_bc.json").read_text())
    neg_bc      = json.loads((model_path / "neg_bc.json").read_text())
    bc          = pos_bc + neg_bc
    target_labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
    examples    = [e["example"] for e in bc]
    domain_desc = Path(config.data.desc_file).read_text()
    train_facts = parse_facts((train_path / "bk.pl").read_text())
    train_eval  = RuleEvaluator(train_facts)

    # Test data
    test_path  = config.data.test_path
    test_pos   = parse_facts((test_path / "pos.pl").read_text())
    test_neg   = parse_facts((test_path / "neg.pl").read_text())
    test_facts = parse_facts((test_path / "bk.pl").read_text())
    y_test     = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
    test_examples = test_pos + test_neg
    test_eval  = RuleEvaluator(test_facts)

    # Initialise model
    if not use_llm:
        model = RandomBoost(config, max_body_literals=args.max_body_literals)
    else:
        from grail.boosting import GRAIL
        model = GRAIL(config)

    model.fit_init(target_labels)

    n_iter = args.iterations or config.boosting.max_iterations
    out_dir = Path(config.output_dir) / config.data.name
    llm_prompt_dir = out_dir / "llm_prompts"
    llm_client = LLMClient(config.llm, prompt_log_dir=llm_prompt_dir) if use_llm else None

    results = []
    skipped = 0
    for i in range(n_iter):
        rule = model.step(
            evaluator=train_eval,
            examples=examples,
            bc=bc,
            target_labels=target_labels,
            llm_client=llm_client,
            domain_desc=domain_desc if use_llm else None,
        )
        if rule is None:
            skipped += 1
            continue

        if len(model.rules) % config.eval_every == 0:
            proba = model.predict_proba(test_eval, test_examples)
            m = compute_metrics(y_test, proba)
            m["iteration"] = len(model.rules)
            results.append(m)
            logger.info(
                f"[{label}] iter={len(model.rules):3d} | "
                f"AUC-ROC={m['auc_roc']:.4f} | "
                f"AUC-PR={m['auc_pr']:.4f} | "
                f"LogLoss={m['log_loss']:.4f}"
            )

    logger.info(f"Done. {len(model.rules)} rules, {skipped} skipped.")
    return results


def run_aleph_ilp(config: ExperimentConfig, args) -> list:
    """
    Traditional ILP: sequential covering + beam search (Aleph-style).

    Learns definite clauses greedily; predicts using Laplace-smoothed
    per-rule probabilities.  Iterative eval written after each rule.
    """
    logger = logging.getLogger("aleph_ilp")

    # Training data
    train_path  = config.data.train_path
    model_path  = config.data.model_path
    pos_bc      = json.loads((model_path / "pos_bc.json").read_text())
    neg_bc      = json.loads((model_path / "neg_bc.json").read_text())
    bc          = pos_bc + neg_bc
    target_labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
    examples    = [e["example"] for e in bc]
    train_facts = parse_facts((train_path / "bk.pl").read_text())
    train_eval  = RuleEvaluator(train_facts)

    # Test data
    test_path  = config.data.test_path
    test_pos   = parse_facts((test_path / "pos.pl").read_text())
    test_neg   = parse_facts((test_path / "neg.pl").read_text())
    test_facts = parse_facts((test_path / "bk.pl").read_text())
    y_test     = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
    test_examples = test_pos + test_neg
    test_eval  = RuleEvaluator(test_facts)

    model = AlephILP(
        max_rules=args.max_rules or config.boosting.max_iterations,
        beam_width=args.beam_width,
        max_body_literals=args.max_body_literals,
        min_pos_coverage=args.min_pos_coverage,
        min_freq=args.min_freq,
    )

    eval_history = model.fit(
        evaluator=train_eval,
        examples=examples,
        target_labels=target_labels,
        pos_bcs=pos_bc,
        eval_every=config.eval_every,
        test_evaluator=test_eval,
        test_examples=test_examples,
        y_test=y_test,
    )

    # If eval_every > 1, ensure a final evaluation always appears
    if not eval_history or eval_history[-1]["iteration"] != len(model.rules):
        proba = model.predict_proba(test_eval, test_examples)
        from grail.metrics import compute_metrics
        m = compute_metrics(y_test, proba)
        m["iteration"] = len(model.rules)
        eval_history.append(m)
        logger.info(
            f"Final: AUC-ROC={m['auc_roc']:.4f} | "
            f"AUC-PR={m['auc_pr']:.4f} | "
            f"LogLoss={m['log_loss']:.4f}"
        )

    return eval_history, model.rule_summary()


def run_boostsrl(config: ExperimentConfig, args) -> list:
    """
    BoostSRL: functional gradient boosting + residual-scored beam search.

    Same loop as GRAIL, but candidate rules are found by exhaustive beam
    search over variable-ized literals scored by MSE on pseudo-residuals.
    Iterative eval written after each boosting step.
    """
    logger = logging.getLogger("boostsrl")
    np.random.seed(config.seed)

    # Training data
    train_path    = config.data.train_path
    model_path    = config.data.model_path
    pos_bc        = json.loads((model_path / "pos_bc.json").read_text())
    neg_bc        = json.loads((model_path / "neg_bc.json").read_text())
    bc            = pos_bc + neg_bc
    target_labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
    examples      = [e["example"] for e in bc]
    train_facts   = parse_facts((train_path / "bk.pl").read_text())
    train_eval    = RuleEvaluator(train_facts)

    # Test data
    test_path     = config.data.test_path
    test_pos      = parse_facts((test_path / "pos.pl").read_text())
    test_neg      = parse_facts((test_path / "neg.pl").read_text())
    test_facts    = parse_facts((test_path / "bk.pl").read_text())
    y_test        = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
    test_examples = test_pos + test_neg
    test_eval     = RuleEvaluator(test_facts)

    model = BoostSRL(
        config,
        beam_width=args.beam_width,
        max_body_literals=args.max_body_literals,
    )
    model.fit_init(target_labels)

    n_iter = args.iterations or config.boosting.max_iterations
    results = []
    skipped = 0

    for _i in range(n_iter):
        rule = model.step(
            evaluator=train_eval,
            examples=examples,
            bc=bc,
            target_labels=target_labels,
        )
        if rule is None:
            skipped += 1
            continue

        if len(model.rules) % config.eval_every == 0:
            proba = model.predict_proba(test_eval, test_examples)
            m = compute_metrics(y_test, proba)
            m["iteration"] = len(model.rules)
            results.append(m)
            logger.info(
                f"[boostsrl] iter={len(model.rules):3d} | "
                f"AUC-ROC={m['auc_roc']:.4f} | "
                f"AUC-PR={m['auc_pr']:.4f} | "
                f"LogLoss={m['log_loss']:.4f}"
            )

    logger.info(f"Done. {len(model.rules)} rules, {skipped} skipped.")

    # Ensure a final eval entry
    if not results or results[-1]["iteration"] != len(model.rules):
        proba = model.predict_proba(test_eval, test_examples)
        m = compute_metrics(y_test, proba)
        m["iteration"] = len(model.rules)
        results.append(m)

    rule_summary = [
        {"rule": r["rule"], "w0": r["w0"], "w1": r["w1"],
         "explanation": r.get("explanation", "")}
        for r in model.rules
    ]
    return results, rule_summary


def run_boosted_rrt(config: ExperimentConfig, args) -> tuple:
    """
    BoostedRRT: functional gradient boosting with full Relational Regression Trees.

    Each weak learner is a binary RRT of depth ≤ max_tree_depth (default: 3),
    grown by recursive MSE-minimising literal selection — the actual RDN-Boost
    algorithm from Natarajan et al. (2012).

    Unlike the BoostSRL stump (depth 1), a depth-d tree assigns up to 2^d
    distinct regression weights, allowing disjunctive specialisation of both
    the covered and uncovered branches.
    """
    logger = logging.getLogger("boosted_rrt")
    np.random.seed(config.seed)

    # Training data
    train_path    = config.data.train_path
    model_path    = config.data.model_path
    pos_bc        = json.loads((model_path / "pos_bc.json").read_text())
    neg_bc        = json.loads((model_path / "neg_bc.json").read_text())
    bc            = pos_bc + neg_bc
    target_labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
    examples      = [e["example"] for e in bc]
    train_facts   = parse_facts((train_path / "bk.pl").read_text())
    train_eval    = RuleEvaluator(train_facts)

    # Test data
    test_path     = config.data.test_path
    test_pos      = parse_facts((test_path / "pos.pl").read_text())
    test_neg      = parse_facts((test_path / "neg.pl").read_text())
    test_facts    = parse_facts((test_path / "bk.pl").read_text())
    y_test        = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
    test_examples = test_pos + test_neg
    test_eval     = RuleEvaluator(test_facts)

    tree_depth = args.tree_depth if hasattr(args, "tree_depth") and args.tree_depth else 3
    model = BoostedRRT(
        config,
        max_tree_depth=tree_depth,
        min_leaf=2,
    )
    model.fit_init(target_labels)

    n_iter = args.iterations or config.boosting.max_iterations
    results = []
    skipped = 0

    for _i in range(n_iter):
        tree = model.step(
            evaluator=train_eval,
            examples=examples,
            bc=bc,
            target_labels=target_labels,
        )
        if tree is None:
            skipped += 1
            if skipped > 5:
                logger.warning("BoostedRRT: too many skipped steps — stopping early.")
                break
            continue
        skipped = 0

        if len(model._trees) % config.eval_every == 0:
            proba = model.predict_proba(test_eval, test_examples)
            m = compute_metrics(y_test, proba)
            m["iteration"] = len(model._trees)
            m["tree_depth"] = tree_depth
            results.append(m)
            logger.info(
                f"[boosted_rrt] iter={len(model._trees):3d} | "
                f"AUC-ROC={m['auc_roc']:.4f} | "
                f"AUC-PR={m['auc_pr']:.4f} | "
                f"LogLoss={m['log_loss']:.4f}"
            )

    # Ensure a final eval entry
    if not results or results[-1]["iteration"] != len(model._trees):
        proba = model.predict_proba(test_eval, test_examples)
        m = compute_metrics(y_test, proba)
        m["iteration"] = len(model._trees)
        m["tree_depth"] = tree_depth
        results.append(m)

    logger.info(f"Done. {len(model._trees)} trees, {skipped} last-skipped.")

    # Build rules output: flat leaf rules PLUS one ASCII visualisation per tree.
    # Stored together in a single dict so the rules JSON is self-contained.
    rules_output = {
        "rules": model.rule_summary(),
        "trees": [
            {
                "tree_idx": i,
                "head": head,
                "visualization": model.visualize_tree(i, fmt="text"),
            }
            for i, (_tree, head) in enumerate(model._trees)
        ],
    }
    return results, rules_output


def run_alphailp(config: ExperimentConfig, args) -> tuple:
    """
    AlphaILP-inspired differentiable ILP.

    Generates a fixed pool of candidate clauses, builds a coverage matrix,
    then learns soft clause-attention weights via Adam + BCE loss (following
    Shindo et al.'s αlphaILP, adapted for relational BK without neural
    perception).  Single-shot (no iteration): returns one metric entry.
    """
    logger = logging.getLogger("alphailp")

    # Training data
    train_path    = config.data.train_path
    model_path    = config.data.model_path
    pos_bc        = json.loads((model_path / "pos_bc.json").read_text())
    neg_bc        = json.loads((model_path / "neg_bc.json").read_text())
    bc            = pos_bc + neg_bc
    target_labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
    examples      = [e["example"] for e in bc]
    train_facts   = parse_facts((train_path / "bk.pl").read_text())
    train_eval    = RuleEvaluator(train_facts)

    # Test data
    test_path     = config.data.test_path
    test_pos      = parse_facts((test_path / "pos.pl").read_text())
    test_neg      = parse_facts((test_path / "neg.pl").read_text())
    test_facts    = parse_facts((test_path / "bk.pl").read_text())
    y_test        = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
    test_examples = test_pos + test_neg
    test_eval     = RuleEvaluator(test_facts)

    pool_size  = args.pool_size or (config.boosting.n_candidates * 6)
    epochs     = args.epochs or 500

    model = AlphaILP(
        pool_size=pool_size,
        beam_width=args.beam_width,
        max_body_literals=args.max_body_literals,
        epochs=epochs,
    )
    model.fit(
        evaluator=train_eval,
        examples=examples,
        target_labels=target_labels,
        pos_bcs=pos_bc,
    )

    proba = model.predict_proba(test_eval, test_examples)
    m = compute_metrics(y_test, proba)
    m["iteration"] = 0
    m["pool_size"] = len(model.clauses)

    logger.info(
        f"AUC-ROC={m['auc_roc']:.4f} | AUC-PR={m['auc_pr']:.4f} | "
        f"LogLoss={m['log_loss']:.4f} | pool={m['pool_size']}"
    )

    return [m], model.rule_summary()


def run_boosted_rdn(config: ExperimentConfig, args) -> tuple:
    """
    BoostedRDN baseline via srlearn (Natarajan et al. 2012 reference impl).

    Trains the Java BoostSRL / SRLBoost engine through srlearn's Python
    wrapper on the raw bk/pos/neg Prolog files.  Auto-infers BoostSRL
    mode declarations from predicate arities in the BK.
    """
    logger = logging.getLogger("boosted_rdn")
    from baselines.boosted_rdn import BoostedRDN
    from grail.metrics import compute_metrics

    train_path = config.data.train_path
    test_path = config.data.test_path

    # Extract target predicate name from config (e.g. "uncle(A,B)" -> "uncle")
    target_pred = config.data.target.split("(")[0].strip()

    # Keep srlearn's work files (train_output.txt, bsrl_data/, learned
    # models, dot files, ...) inside this run's results directory rather
    # than polluting the installed srlearn package.
    rdn_work_dir = Path(config.output_dir) / config.data.name / "boosted_rdn"
    rdn_work_dir.mkdir(parents=True, exist_ok=True)

    modes_path = None
    if (train_path / "modes.pl").exists():
        modes_path = train_path / "modes.pl"
    elif (config.data.model_path / "bkmodes.pl").exists():
        modes_path = config.data.model_path / "bkmodes.pl"

    modes = None
    if modes_path:
        try:
            from baselines.boosted_rdn import _parse_modes_text
            modes = _parse_modes_text(modes_path.read_text())
            if not modes:
                logger.warning(f"modes file {modes_path} had no usable mode lines")
        except Exception as e:
            logger.warning(f"Failed to parse modes file {modes_path}: {e}")

    model = BoostedRDN(
        n_estimators=args.iterations or 10,
        max_tree_depth=args.tree_depth,
        output_dir=rdn_work_dir,
    )
    model.fit(
        train_bk_text=(train_path / "bk.pl").read_text(),
        train_pos_text=(train_path / "pos.pl").read_text(),
        train_neg_text=(train_path / "neg.pl").read_text(),
        target=target_pred,
        modes=modes,
    )

    proba = model.predict_proba(
        test_bk_text=(test_path / "bk.pl").read_text(),
        test_pos_text=(test_path / "pos.pl").read_text(),
        test_neg_text=(test_path / "neg.pl").read_text(),
    )
    test_pos = parse_facts((test_path / "pos.pl").read_text())
    test_neg = parse_facts((test_path / "neg.pl").read_text())
    y_test = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])

    m = compute_metrics(y_test, proba)
    m["iteration"] = model.n_estimators
    logger.info(
        f"Final: AUC-ROC={m['auc_roc']:.4f} | AUC-PR={m['auc_pr']:.4f} | "
        f"LogLoss={m['log_loss']:.4f} | trees={model.n_estimators}"
    )

    return [m], model.rule_summary()


def run_neurallp(config: ExperimentConfig, args) -> tuple:
    """
    NeuralLP (Yang et al. 2017): differentiable rule learning via LSTM-controlled
    operator attention over relation matrices.

    Faithful PyTorch reimplementation: LSTM controller produces per-step softmax
    attention over 2R operators (R forward + R inverse), with memory attention
    over previously computed cells.  Trained end-to-end with BCE loss.
    Single-shot (no iteration): returns one metric entry.
    """
    logger = logging.getLogger("neurallp")

    # Training data
    train_path    = config.data.train_path
    model_path    = config.data.model_path
    pos_bc        = json.loads((model_path / "pos_bc.json").read_text())
    neg_bc        = json.loads((model_path / "neg_bc.json").read_text())
    bc            = pos_bc + neg_bc
    target_labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
    examples      = [e["example"] for e in bc]

    # Use BK facts PLUS all ground literals from bottom clauses.
    # The BCs are generated by Prolog inference (which evaluates derived rules),
    # so their body literals include materialized derived predicates not present
    # as ground facts in bk.pl (e.g. brother/2, father/2 defined by rules).
    train_facts = parse_facts((train_path / "bk.pl").read_text())
    bc_body_facts = list({lit for entry in bc for lit in entry.get("body", [])})
    train_facts_extended = list(set(train_facts) | set(bc_body_facts))

    # Test data
    test_path     = config.data.test_path
    test_pos      = parse_facts((test_path / "pos.pl").read_text())
    test_neg      = parse_facts((test_path / "neg.pl").read_text())
    test_facts    = parse_facts((test_path / "bk.pl").read_text())
    y_test        = np.concatenate([np.ones(len(test_pos)), np.zeros(len(test_neg))])
    test_examples = test_pos + test_neg

    # For test, materialise all binary predicates via Prolog.
    # Prolog rules like "father(X,Y) :- parent(X,Y), male(X)" are loaded by
    # the evaluator; we enumerate all solutions to obtain ground atoms.
    # We use predicates appearing in train BC body literals as the target set.
    import re as _re
    test_eval = RuleEvaluator(test_facts)

    # Collect all (predicate, arity) pairs from train BC body literals
    bc_preds: set = set()
    for lit in bc_body_facts:
        m = _re.match(r'^(\w+)\((.+)\)$', lit)
        if m:
            pred_name = m.group(1)
            n_args = len(m.group(2).split(","))
            bc_preds.add((pred_name, n_args))

    test_facts_extended = list(test_facts)
    for pred_name, arity in bc_preds:
        if arity == 1:
            qvars = "X"
            tmpl  = "{pred}({X})"
        elif arity == 2:
            qvars = "X, Y"
            tmpl  = None  # handled below
        else:
            continue  # skip higher arities
        try:
            if arity == 1:
                for sol in test_eval.prolog.query(f"{pred_name}(X)"):
                    test_facts_extended.append(f"{pred_name}({sol['X']})")
            else:
                for sol in test_eval.prolog.query(f"{pred_name}(X, Y)"):
                    test_facts_extended.append(
                        f"{pred_name}({sol['X']}, {sol['Y']})"
                    )
        except Exception:
            pass  # predicate undefined in test Prolog; skip

    max_depth  = args.max_depth  or 3
    max_chains = args.max_chains or 200
    # Original Neural-LP uses lr=0.001 (Adam); 100–200 epochs is sufficient
    # for the small ILP datasets we use.  The old default of 500/lr=0.02 was
    # tuned for the legacy chain-enumeration approach and is inappropriate
    # for the LSTM-based model.
    epochs     = args.epochs or 200

    model = NeuralLP(
        max_depth=max_depth,
        max_chains=max_chains,
        lr=0.001,           # original Neural-LP default (Adam)
        epochs=epochs,
        rnn_state_size=128, # original default
        norm=True,          # original: L1 normalisation enabled
        grad_clip=5.0,      # original: clip gradients to ±5
    )
    model.fit(
        train_facts=train_facts_extended,
        examples=examples,
        target_labels=target_labels,
    )

    proba = model.predict_proba(test_facts_extended, test_examples)
    m = compute_metrics(y_test, proba)
    m["iteration"] = 0
    m["n_chains"] = len(model.chains_)

    logger.info(
        f"AUC-ROC={m['auc_roc']:.4f} | AUC-PR={m['auc_pr']:.4f} | "
        f"LogLoss={m['log_loss']:.4f} | chains={m['n_chains']}"
    )

    return [m], model.rule_summary()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="GRAIL Baseline Runner")
    parser.add_argument("--config",    required=True,
                        help="Path to YAML config file")
    parser.add_argument("--baseline",  required=True,
                        choices=["direct_llm", "one_shot", "random_boost",
                                 "uniform_boost", "aleph_ilp", "boostsrl",
                                 "boosted_rrt", "boosted_rdn", "alphailp",
                                 "neurallp"],
                        help="Which baseline to run")
    parser.add_argument("--iterations", type=int, default=None,
                        help="Boosting iterations (random_boost / uniform_boost only)")
    parser.add_argument("--n-rules",   type=int, default=None, dest="n_rules",
                        help="Number of rules for one_shot baseline")
    parser.add_argument("--max-body-literals", type=int, default=3,
                        dest="max_body_literals",
                        help="Max body literals per rule (random_boost / aleph_ilp)")
    parser.add_argument("--max-rules", type=int, default=None, dest="max_rules",
                        help="Max rules to learn (aleph_ilp; default: max_iterations)")
    parser.add_argument("--beam-width", type=int, default=5, dest="beam_width",
                        help="Beam width for search (aleph_ilp; default: 5)")
    parser.add_argument("--min-pos-coverage", type=int, default=2,
                        dest="min_pos_coverage",
                        help="Min positives a rule must cover (aleph_ilp; default: 2)")
    parser.add_argument("--min-freq", type=int, default=1, dest="min_freq",
                        help="Min BC frequency for candidate literals (aleph_ilp; "
                             "increase to 2-3 for large datasets; default: 1)")
    parser.add_argument("--pool-size", type=int, default=None, dest="pool_size",
                        help="Clause pool size for alphailp (default: n_candidates*6)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Gradient descent epochs for alphailp/neurallp (default: 500)")
    parser.add_argument("--tree-depth", type=int, default=3, dest="tree_depth",
                        help="Max depth of each Relational Regression Tree for "
                             "boosted_rrt (default: 3)")
    parser.add_argument("--max-depth", type=int, default=None, dest="max_depth",
                        help="Max chain depth for neurallp (default: 3)")
    parser.add_argument("--max-chains", type=int, default=None, dest="max_chains",
                        help="Max number of relation chains for neurallp (default: 200)")
    parser.add_argument("--output-dir", default=None,
                        help="Override output directory (default: config output_dir)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger("run_baseline")

    config = ExperimentConfig.from_yaml(args.config)
    if args.output_dir:
        config.output_dir = args.output_dir
    set_global_seed(config.seed)
    out_dir = Path(config.output_dir) / config.data.name
    out_dir.mkdir(parents=True, exist_ok=True)

    rules_summary = None

    if args.baseline == "direct_llm":
        results = run_direct_llm(config, args)
    elif args.baseline == "one_shot":
        out = run_one_shot(config, args)
        results, rules_summary = out
    elif args.baseline == "random_boost":
        results = run_boosting_baseline(config, args, use_llm=False)
    elif args.baseline == "uniform_boost":
        results = run_boosting_baseline(config, args, use_llm=True)
    elif args.baseline == "aleph_ilp":
        results, rules_summary = run_aleph_ilp(config, args)
    elif args.baseline == "boostsrl":
        results, rules_summary = run_boostsrl(config, args)
    elif args.baseline == "boosted_rrt":
        results, rules_summary = run_boosted_rrt(config, args)
    elif args.baseline == "boosted_rdn":
        results, rules_summary = run_boosted_rdn(config, args)
    elif args.baseline == "alphailp":
        results, rules_summary = run_alphailp(config, args)
    elif args.baseline == "neurallp":
        results, rules_summary = run_neurallp(config, args)

    # Save metrics
    out_path = out_dir / f"{args.baseline}.json"
    out_path.write_text(json.dumps(results, indent=2))
    logger.info(f"Results saved → {out_path}")

    # Save rule summary (one_shot only)
    if rules_summary is not None:
        rules_path = out_dir / f"{args.baseline}_rules.json"
        rules_path.write_text(json.dumps(rules_summary, indent=2))
        logger.info(f"Rule summary saved → {rules_path}")

    # Print final summary
    if results:
        last = results[-1]
        print(f"\n[{args.baseline}] Final: AUC-ROC={last['auc_roc']:.4f} | "
              f"AUC-PR={last['auc_pr']:.4f} | LogLoss={last['log_loss']:.4f}")


if __name__ == "__main__":
    main()
