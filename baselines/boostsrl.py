"""
BoostSRL-style baseline.

Reimplements the core of Natarajan et al.'s BoostSRL algorithm (2012) in Python:
functional gradient boosting over first-order logic, where the weak learner at
each step is found by **beam search over variable-ized body literals scored by
residual MSE reduction** — instead of querying an LLM.

Algorithm per boosting step
---------------------------
1. Compute pseudo-residuals r_i = y_i - σ(F_{t-1}(x_i)).
2. Sample bottom clauses (inherits GRAIL._sample_examples strategy).
3. Build variable-ized hypothesis language from sampled positive BCs.
4. Beam search: greedily extend clause body with one literal per depth,
   scoring each partial clause by MSE(r, φ(x)) on the training set.
   Return the top-k clauses from the beam across all depths.
5. Select the best rule (find_best_rule — identical to GRAIL).
6. Update F: F_t = F_{t-1} + η·φ_t.

Comparison to paper baselines
------------------------------
  GRAIL:       LLM proposes candidates → gradient selects best.
  RandomBoost: random literal sampling → gradient selects best.
  AlephILP:    F1-guided beam search, sequential covering (no boosting).
  BoostSRL:    MSE-guided beam search, gradient boosting (no LLM).
               ← This is the "fully classical" control, identical framework
                 to GRAIL but replacing the LLM oracle with exhaustive search.

References
----------
Natarajan et al. (2012) "Gradient-based Boosting for Statistical Relational
Learning: The Relational Dependency Network Case." Machine Learning 86(1).

Khot et al. (2011) "Learning Markov Logic Networks via Functional Gradient
Boosting." ICDM 2011.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import expit

from grail.boosting import GRAIL, find_best_rule
from grail.config import ExperimentConfig
from grail.evaluator import RuleEvaluator, compute_optimal_leaf_values
from sklearn.metrics import mean_squared_error

# Re-use variable-ization utilities from the AlephILP baseline
from baselines.aleph_ilp import (
    _extract_candidate_literals,
    _infer_head,
    _parse_atom,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Residual-scored beam search
# ---------------------------------------------------------------------------

def _mse_for_rule(
    rule_str: str,
    evaluator: RuleEvaluator,
    examples: List[str],
    residuals: np.ndarray,
) -> Optional[float]:
    """
    Return MSE of the 1-stump approximation for this rule, or None on error.
    Lower MSE = better rule.
    """
    try:
        mask = evaluator.apply_rule(rule_str, examples)
    except Exception:
        return None

    n_cov = mask.sum()
    if n_cov == 0 or n_cov == len(mask):
        return None          # degenerate — skip

    w0, w1 = compute_optimal_leaf_values(residuals, mask)
    pred = np.where(mask == 1, w1, w0)
    return float(mean_squared_error(residuals, pred))


def _beam_search_candidates(
    head: str,
    candidate_literals: List[str],
    evaluator: RuleEvaluator,
    examples: List[str],
    residuals: np.ndarray,
    beam_width: int,
    max_body_literals: int,
    n_candidates: int,
) -> List[Dict]:
    """
    Beam search over clause bodies scored by residual MSE.

    Returns up to n_candidates candidate dicts {"rule": str, "explanation": str}
    — the top-scoring partial clauses seen across all search depths.

    Design note: degenerate single-literal clauses (covering all or no examples)
    are kept in the beam as building blocks — they can combine with further
    literals to form non-degenerate multi-literal rules (e.g. acted_in(A,V0)
    is degenerate alone, but acted_in(A,V0),directed(B,V0) is not).
    Only non-degenerate rules are added to all_candidates for final scoring.
    """
    # Each beam entry: (body_literals_list, coverage_mask)
    # Start with empty body = covers all examples
    init_mask = np.ones(len(examples), dtype=bool)
    beam: List[Tuple[List[str], np.ndarray]] = [([], init_mask)]

    # Collect non-degenerate rules encountered during search: (mse, rule_str)
    all_candidates: List[Tuple[float, str]] = []

    for _depth in range(max_body_literals):
        # (mse_or_inf, body_lits, mask) — mse=inf for degenerate beam entries
        next_beam: List[Tuple[float, List[str], np.ndarray]] = []

        for body_lits, _parent_mask in beam:
            used = set(body_lits)

            for lit in candidate_literals:
                if lit in used:
                    continue

                new_lits = body_lits + [lit]
                rule_str = f"{head} :- {', '.join(new_lits)}"

                try:
                    mask = evaluator.apply_rule(rule_str, examples).astype(bool)
                except Exception:
                    continue

                n_cov = mask.sum()
                if n_cov == 0:
                    # Covers nothing — useless even as a building block
                    continue

                if n_cov < len(mask):
                    # Non-degenerate: score by MSE and record as candidate
                    w0, w1 = compute_optimal_leaf_values(residuals, mask.astype(int))
                    pred = np.where(mask, w1, w0)
                    mse = float(mean_squared_error(residuals, pred))
                    all_candidates.append((mse, rule_str))
                    next_beam.append((mse, new_lits, mask))
                else:
                    # Degenerate (covers all) — keep in beam as building block
                    # Use worst-possible MSE so it ranks last in beam selection
                    next_beam.append((np.inf, new_lits, mask))

        if not next_beam:
            break

        # Keep top beam_width partial clauses (non-degenerate first)
        next_beam.sort(key=lambda x: x[0])
        beam = [(lits, mask) for _, lits, mask in next_beam[:beam_width]]

    if not all_candidates:
        return []

    # Return top n_candidates by MSE
    all_candidates.sort(key=lambda x: x[0])
    return [
        {
            "rule": rule_str,
            "explanation": f"BoostSRL beam search (MSE={mse:.6f})",
        }
        for mse, rule_str in all_candidates[:n_candidates]
    ]


# ---------------------------------------------------------------------------
# BoostSRL class
# ---------------------------------------------------------------------------

class BoostSRL(GRAIL):
    """
    BoostSRL: functional gradient boosting with systematic clause search.

    Identical to GRAIL except _propose_candidates() is replaced by a
    beam search over variable-ized literals from sampled positive BCs,
    scored by residual MSE (the same criterion used in find_best_rule).

    Args:
        config:            ExperimentConfig.
        beam_width:        Beam width for clause search (default: 5).
        max_body_literals: Maximum clause body length (default: 3).
    """

    def __init__(
        self,
        config: ExperimentConfig,
        beam_width: int = 5,
        max_body_literals: int = 3,
    ):
        super().__init__(config)
        self.beam_width = beam_width
        self.max_body_literals = max_body_literals
        # Injected by step() for use in _propose_candidates()
        self._current_evaluator: Optional[RuleEvaluator] = None
        self._current_examples: Optional[List[str]] = None
        self._current_residuals: Optional[np.ndarray] = None

    def _propose_candidates(
        self,
        pos_bcs: List[Dict],
        neg_bcs: List[Dict],
        llm_client=None,       # ignored — no LLM needed
        domain_desc=None,      # ignored
    ) -> List[Dict]:
        """
        Override: generate candidates via residual-scored beam search.

        Requires self._current_{evaluator,examples,residuals} to be set
        by step() before this is called.
        """
        if (
            self._current_evaluator is None
            or self._current_examples is None
            or self._current_residuals is None
        ):
            logger.warning("BoostSRL: search context not set — returning empty candidates")
            return []

        candidate_lits = _extract_candidate_literals(pos_bcs)
        if not candidate_lits:
            logger.debug("BoostSRL: no variable-ized literals found in sampled BCs")
            return []

        # Infer head template from positive BC examples
        pos_example_strs = [bc.get("example", bc.get("head", "")) for bc in pos_bcs]
        pos_labels = np.ones(len(pos_example_strs))
        try:
            head = _infer_head(pos_example_strs, pos_labels)
        except ValueError:
            logger.debug("BoostSRL: could not infer head template")
            return []

        n_candidates = self.config.boosting.n_candidates
        logger.debug(
            f"BoostSRL beam search: head={head} | "
            f"{len(candidate_lits)} literals | beam_width={self.beam_width} | "
            f"max_body={self.max_body_literals}"
        )

        return _beam_search_candidates(
            head=head,
            candidate_literals=candidate_lits,
            evaluator=self._current_evaluator,
            examples=self._current_examples,
            residuals=self._current_residuals,
            beam_width=self.beam_width,
            max_body_literals=self.max_body_literals,
            n_candidates=n_candidates,
        )

    def step(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
        bc: List[Dict],
        target_labels: np.ndarray,
        llm_client=None,
        domain_desc=None,
    ):
        """
        Override step() to inject search context before _propose_candidates().

        Everything else (residual computation, sampling, rule selection,
        weight update) is inherited from GRAIL.step().
        """
        # Compute residuals here so beam search can use them
        F = self.predict_scores(evaluator, examples)
        p = expit(F)
        residuals = target_labels - p

        # Inject context for _propose_candidates()
        self._current_evaluator = evaluator
        self._current_examples = examples
        self._current_residuals = residuals

        # Delegate to parent; it will re-compute residuals (cheap) and call
        # _propose_candidates() which now has context available.
        result = super().step(
            evaluator=evaluator,
            examples=examples,
            bc=bc,
            target_labels=target_labels,
            llm_client=None,
            domain_desc=None,
        )

        # Clear context
        self._current_evaluator = None
        self._current_examples = None
        self._current_residuals = None

        return result
