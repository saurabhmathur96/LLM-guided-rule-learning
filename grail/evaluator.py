"""
Prolog-based rule evaluation for GRAIL.

RuleEvaluator maintains a persistent Prolog instance loaded with background
knowledge and supports temporary assertion/retraction of candidate rules for
coverage-mask computation.

The leaf-weight formula is derived from minimising the L2 loss:

    min_{w0,w1} Σ_i (r_i - [w1·m_i + w0·(1-m_i)])²

Setting partial derivatives to zero yields the closed-form solution:

    w1 = mean(r_i : m_i = 1)
    w0 = mean(r_i : m_i = 0)

This is the exact L2-optimal leaf value for a binary stump.  It differs
from the Newton step used in XGBoost/LightGBM for log-loss, which is
Σr_i / Σp_i(1-p_i).  The two coincide when all p_i ≈ 0.5 (early boosting
iterations), but diverge when the model becomes confident.  The L2 formula
is simpler to compute and sufficient for the symbolic hypothesis space where
exact leaf optimisation is less critical than hypothesis quality.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

import numpy as np
from pyswip import Prolog

logger = logging.getLogger(__name__)


def parse_facts(text: str) -> List[str]:
    """
    Extract Prolog clauses (facts and rules) from raw text.

    Strips comments, trailing dots, and blank lines.  Returns both ground
    facts (``parent(tom, ann)``) and rules (``father(X,Y) :- parent(X,Y), male(X)``).
    The result can be fed directly into ``RuleEvaluator`` which needs rules
    loaded for derived predicates to work.
    """
    facts = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("%"):
            # Remove inline comments
            code = re.sub(r'%.*$', '', stripped).strip()
            if code.endswith("."):
                code = code.rstrip(".")
                if code:
                    facts.append(code)
    return facts


class RuleEvaluator:
    """
    Evaluates first-order logic rules against a Prolog knowledge base.

    Thread-safety: not thread-safe (PySwip uses a global Prolog instance).
    Instantiate one evaluator per process.
    """

    def __init__(self, facts: List[str], library_path: Optional[str] = None):
        self.prolog = Prolog()
        if library_path is not None:
            self.prolog.consult(str(library_path))
        self.facts = facts
        for fact in facts:
            self.prolog.assertz(fact)

    def apply_rule(self, rule_string: str, queries: List[str]) -> np.ndarray:
        """
        Temporarily asserts a rule, evaluates each query, retracts the rule.

        Returns:
            Binary np.ndarray of shape (len(queries),):
            1 where the query succeeds under the rule, 0 otherwise.

        Raises:
            Exception: propagated from PySwip if the rule cannot be asserted
            (caller should catch and treat as invalid candidate).
        """
        rule = rule_string.rstrip(".")
        try:
            self.prolog.assertz(rule)
            predictions = [
                1 if list(self.prolog.query(q.rstrip("."), maxresult=1)) else 0
                for q in queries
            ]
            return np.array(predictions, dtype=np.int32)
        finally:
            try:
                self.prolog.retract(rule)
            except Exception:
                # Rule may not have been asserted if assertz itself failed
                pass

    def apply_weighted_rule(
        self,
        rule_string: str,
        w0: float,
        w1: float,
        queries: List[str],
    ) -> np.ndarray:
        """Returns w1 where the rule fires, w0 otherwise."""
        mask = self.apply_rule(rule_string, queries)
        return np.where(mask == 1, w1, w0).astype(float)


def compute_optimal_leaf_values(
    residuals: np.ndarray,
    mask: np.ndarray,
) -> Tuple[float, float]:
    """
    Closed-form optimal leaf values for a binary decision stump under L2 loss.

    Minimises Σ_i (r_i - [w1·m_i + w0·(1-m_i)])² over (w0, w1).

    Args:
        residuals: Pseudo-residuals r_i = y_i - σ(F_{t-1}(x_i)).
        mask:      Binary coverage mask; 1 where the rule fires.

    Returns:
        (w0, w1): leaf values for uncovered and covered partitions.
    """
    covered = mask == 1
    w1 = float(residuals[covered].mean()) if covered.any() else 0.0
    w0 = float(residuals[~covered].mean()) if (~covered).any() else 0.0
    # Guard against NaN from empty slices or corrupted residuals
    if np.isnan(w0):
        w0 = 0.0
    if np.isnan(w1):
        w1 = 0.0
    return w0, w1
