"""
Random-boost baseline (ablation).

Identical gradient boosting loop as GRAIL, but candidate rules are generated
by randomly sampling literals from training examples' bottom clauses instead
of querying the LLM.

Rule construction:
  1. Sample a random positive bottom clause.
  2. Sample k ∈ {1, 2, 3} literals uniformly at random from its body.
  3. Form rule: head :- lit_1, lit_2, ..., lit_k
  4. Repeat n_candidates times to build the candidate pool.
  5. Select by MSE on residuals — identical to GRAIL.

Paper role: ablates the LLM's contribution to hypothesis quality. If GRAIL
outperforms RandomBoost, the LLM's domain knowledge provides signal beyond
what random syntactic exploration can find in the same number of evaluations.

This is the strongest "no-LLM" ablation because it uses the same bottom
clause structure, same boosting framework, and same rule selection criterion —
only the source of candidate rules changes.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np

from grail.boosting import GRAIL
from grail.config import ExperimentConfig

logger = logging.getLogger(__name__)


def _random_rules_from_bcs(
    pos_bcs: List[Dict],
    n_candidates: int,
    max_body_literals: int,
    rng: np.random.Generator,
) -> List[Dict]:
    """
    Generate random candidate rules by sampling literals from bottom clauses.

    Args:
        pos_bcs:           Bottom clauses of the sampled positive examples.
        n_candidates:      Number of rules to generate.
        max_body_literals: Maximum number of body literals per rule (sampled
                           uniformly from 1..max_body_literals).
        rng:               Seeded numpy random generator.

    Returns:
        List of candidate dicts with keys "rule" and "explanation".
    """
    candidates = []
    attempts = 0
    max_attempts = n_candidates * 20  # guard against degenerate BCs

    while len(candidates) < n_candidates and attempts < max_attempts:
        attempts += 1

        # Pick a random bottom clause
        bc = pos_bcs[rng.integers(len(pos_bcs))]
        body_literals = bc.get("body", [])
        head = bc.get("head", "")

        if not body_literals or not head:
            continue

        # Sample k literals
        k = int(rng.integers(1, min(max_body_literals, len(body_literals)) + 1))
        chosen = rng.choice(body_literals, size=k, replace=False).tolist()
        body_str = ", ".join(chosen)
        rule_str = f"{head} :- {body_str}"

        candidates.append({
            "rule": rule_str,
            "explanation": f"Random {k}-literal conjunction from bottom clause of {bc.get('example', '?')}",
        })

    if len(candidates) < n_candidates:
        logger.warning(
            f"RandomBoost: only generated {len(candidates)}/{n_candidates} candidates "
            f"(bottom clauses may be too small)"
        )

    return candidates


class RandomBoost(GRAIL):
    """
    Gradient boosting with random rule proposals (no LLM).

    Subclasses GRAIL and overrides only _propose_candidates().
    All boosting math, sampling, weight learning, and deduplication are
    inherited unchanged — ensuring a controlled ablation.

    Args:
        config:            ExperimentConfig.
        max_body_literals: Max body size for randomly generated rules.
                           Default 3 (balances specificity and validity rate).
    """

    def __init__(self, config: ExperimentConfig, max_body_literals: int = 3):
        super().__init__(config)
        self.max_body_literals = max_body_literals

    def _propose_candidates(
        self,
        pos_bcs: List[Dict],
        neg_bcs: List[Dict],
        llm_client=None,      # ignored — random generation needs no LLM
        domain_desc=None,     # ignored
    ) -> List[Dict]:
        """
        Override: generate candidates by random literal sampling.

        Uses only positive bottom clauses for rule construction (negative
        BCs serve as counter-patterns in the LLM baseline but have no role
        in purely syntactic random generation).
        """
        return _random_rules_from_bcs(
            pos_bcs=pos_bcs,
            n_candidates=self.config.boosting.n_candidates,
            max_body_literals=self.max_body_literals,
            rng=self._rng,
        )
