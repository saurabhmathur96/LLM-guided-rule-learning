"""
One-shot LLM baseline.

A single LLM call generates N rules from a random sample of training examples
(no residual weighting, no iteration). All valid rules are evaluated over the
training set to produce a binary coverage matrix X ∈ {0,1}^{n×K}. A logistic
regression is then fit on X to learn jointly optimal rule weights.

At inference, P(y=1|x) = σ(X_test @ w + b) where w, b are the logistic
regression coefficients and intercept.

Paper role: ablates the *iterative boosting* component of GRAIL. If GRAIL
outperforms this baseline, it demonstrates that residual-guided, adaptive
rule addition is valuable — not just that LLM-proposed rules are good.

Key differences from GRAIL:
  1. One LLM call total (vs. T calls in GRAIL).
  2. All rule weights fit jointly via logistic regression (vs. greedy
     sequential leaf-weight learning in GRAIL).
  3. No residual-guided sampling — examples are drawn uniformly.
  4. No deduplication at proposal time (LR handles redundant features).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from grail.config import ExperimentConfig
from grail.evaluator import RuleEvaluator
from grail.llm import LLMClient

logger = logging.getLogger(__name__)


class OneShotBaseline:
    """
    One-shot LLM rule generation with logistic regression weight learning.

    Args:
        config:      Full ExperimentConfig.
        n_rules:     Number of rules to request from the LLM.
                     Defaults to config.boosting.n_candidates * 4 to give
                     a comparable "rule budget" to GRAIL over T iterations.
        lr_C:        Inverse regularisation strength for LogisticRegression.
                     Higher = less regularisation. Default 1.0.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        n_rules: Optional[int] = None,
        lr_C: float = 1.0,
    ):
        self.config = config
        self.n_rules = n_rules  # resolved in fit()
        self.lr_C = lr_C

        self.rules: List[Dict] = []          # valid rules with coverage info
        self.clf: Optional[LogisticRegression] = None
        self._rng = np.random.default_rng(config.seed)

    def fit(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
        bc: List[Dict],
        target_labels: np.ndarray,
        llm_client: LLMClient,
        domain_desc: str,
    ) -> None:
        """
        Generate rules in one LLM call, evaluate them, fit logistic regression.

        Args:
            evaluator:     Prolog evaluator with training BK loaded.
            examples:      Training example query strings.
            bc:            All bottom clauses (pos + neg, matched to examples).
            target_labels: Binary labels (1=positive, 0=negative).
            llm_client:    Configured LLM client.
            domain_desc:   Natural-language domain description.
        """
        cfg = self.config.boosting
        n_rules = self.n_rules or cfg.n_candidates * 4

        # --- Uniform random sample of bottom clauses (no residual weighting) ---
        n_sample = cfg.sample_size // 2
        pos_idx = np.where(target_labels == 1)[0]
        neg_idx = np.where(target_labels == 0)[0]

        sampled_pos_idx = self._rng.choice(pos_idx, size=min(n_sample, len(pos_idx)), replace=False)
        sampled_neg_idx = self._rng.choice(neg_idx, size=min(n_sample, len(neg_idx)), replace=False)
        pos_bcs = [bc[i] for i in sampled_pos_idx]
        neg_bcs = [bc[i] for i in sampled_neg_idx]

        # --- Single LLM call ---
        logger.info(f"One-shot: requesting {n_rules} rules from LLM…")
        candidates = llm_client.generate_rules(
            target=self.config.data.target,
            pos_bcs=pos_bcs,
            neg_bcs=neg_bcs,
            existing_rules=[],   # no existing rules — one-shot
            domain_desc=domain_desc,
            n_candidates=n_rules,
            max_retries=self.config.boosting.max_retries,
            prompt_label="one_shot",
            prompt_meta={"iteration": 1},
        )

        if not candidates:
            raise RuntimeError("One-shot LLM call returned no candidates.")

        # --- Evaluate all valid rules → build coverage matrix ---
        valid_rules: List[Dict] = []
        coverage_cols: List[np.ndarray] = []

        for item in candidates:
            try:
                mask = evaluator.apply_rule(item["rule"], examples)
                n_cov = mask.sum()
                if n_cov == 0 or n_cov == len(examples):
                    logger.debug(f"Degenerate rule skipped (cov={n_cov}): {item['rule']}")
                    continue
                item["coverage"] = int(n_cov)
                valid_rules.append(item)
                coverage_cols.append(mask)
            except Exception as exc:
                logger.debug(f"Rule failed evaluation: {item['rule']} — {exc}")

        if not valid_rules:
            raise RuntimeError("No valid rules after Prolog evaluation.")

        logger.info(
            f"One-shot: {len(valid_rules)}/{len(candidates)} rules passed evaluation"
        )

        # --- Fit logistic regression on coverage matrix ---
        X = np.column_stack(coverage_cols).astype(float)   # (n_train, n_valid_rules)
        self.clf = LogisticRegression(
            C=self.lr_C,
            fit_intercept=True,
            max_iter=1000,
            solver="lbfgs",
        ).fit(X, target_labels)

        self.rules = valid_rules
        logger.info(
            f"One-shot: logistic regression fit on {X.shape[1]} rules, "
            f"{X.shape[0]} examples"
        )

    def _build_feature_matrix(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
    ) -> np.ndarray:
        """Build binary coverage matrix for a set of examples."""
        cols = []
        for rule_dict in self.rules:
            try:
                mask = evaluator.apply_rule(rule_dict["rule"], examples)
            except Exception:
                mask = np.zeros(len(examples), dtype=np.int32)
            cols.append(mask)
        return np.column_stack(cols).astype(float)

    def predict_proba(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
    ) -> np.ndarray:
        """
        P(y=1 | x) for each example using the fitted logistic regression.

        Returns:
            np.ndarray of shape (len(examples),).
        """
        if self.clf is None:
            raise RuntimeError("Call fit() before predict_proba().")
        X = self._build_feature_matrix(evaluator, examples)
        return self.clf.predict_proba(X)[:, 1]

    def rule_summary(self) -> List[Dict]:
        """Returns rules annotated with their learned logistic regression coefficients."""
        if self.clf is None:
            return self.rules
        coefs = self.clf.coef_[0]
        return [
            {**r, "lr_coef": float(c)}
            for r, c in zip(self.rules, coefs)
        ]
