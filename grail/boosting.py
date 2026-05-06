"""
GRAIL: core gradient boosting algorithm.

Theory summary
--------------
GRAIL implements functional gradient boosting (Friedman 2001) over a
first-order logic hypothesis space H, where each weak learner h ∈ H is a
binary decision stump parameterised by a Prolog rule.

At iteration t the model is:

    F_t(x) = F_0 + η · Σ_{k=1}^{t} φ_k(x)

where F_0 = log(n+/n-) (log-odds prior), η is the shrinkage/learning-rate,
and each φ_k(x) = w_k^1 if rule k fires on x, else w_k^0.

The pseudo-residuals r_i = y_i - σ(F_{t-1}(x_i)) are computed at each step.
An LLM is queried with high-residual examples (as bottom clauses) and returns
n_candidates candidate rules. Each candidate is evaluated in Prolog to obtain
a coverage mask m ∈ {0,1}^n; the optimal leaf weights are computed in closed
form (see evaluator.py); and the rule minimising MSE on residuals is selected.

Duplicate detection uses coverage-mask equality, so syntactically different
rules with identical extensions are treated as duplicates.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import expit, softmax
from sklearn.metrics import mean_squared_error

from .config import ExperimentConfig
from .evaluator import RuleEvaluator, compute_optimal_leaf_values
from .llm import LLMClient

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rule selection helpers
# ---------------------------------------------------------------------------

def _try_evaluate(
    evaluator: RuleEvaluator,
    rule: str,
    examples: List[str],
) -> Optional[np.ndarray]:
    """Returns coverage mask, or None if the rule is invalid."""
    try:
        return evaluator.apply_rule(rule, examples)
    except Exception as exc:
        logger.debug(f"Rule evaluation failed ({rule!r}): {exc}")
        return None


def _is_degenerate(mask: np.ndarray) -> bool:
    """True if the rule covers all or no examples (uninformative stump)."""
    n = mask.sum()
    return n == 0 or n == len(mask)


def _is_duplicate(mask: np.ndarray, existing: List[np.ndarray]) -> bool:
    """True if mask is identical to any already-selected rule's coverage."""
    return any(np.array_equal(mask, m) for m in existing)


def find_best_rule(
    candidates: List[Dict],
    evaluator: RuleEvaluator,
    examples: List[str],
    residuals: np.ndarray,
    existing_masks: List[np.ndarray],
    allow_duplicates: bool = False,
) -> Tuple[Optional[Dict], Optional[Tuple[float, float]], float]:
    """
    Evaluate candidate rules and return the one minimising MSE on residuals.

    Skips rules that:
      - fail Prolog evaluation (syntax error, unknown predicate, etc.)
      - cover all or no examples (degenerate stumps)
      - have a coverage mask identical to an already-selected rule

    Args:
        candidates:      List of {"rule": str, "explanation": str} dicts.
        evaluator:       Prolog evaluator loaded with background knowledge.
        examples:        Training example query strings.
        residuals:       Pseudo-residuals r_i = y_i - σ(F_{t-1}(x_i)).
        existing_masks:  Coverage masks of already-selected rules (for dedup).
        allow_duplicates: If True, skip the duplicate check.

    Returns:
        (best_rule_dict, (w0, w1), min_mse)
        Returns (None, None, inf) if no valid rule is found.
    """
    best_rule: Optional[Dict] = None
    best_weights: Optional[Tuple[float, float]] = None
    min_mse = np.inf

    for item in candidates:
        mask = _try_evaluate(evaluator, item["rule"], examples)
        if mask is None:
            continue
        if _is_degenerate(mask):
            logger.debug(f"Degenerate rule skipped (coverage {mask.sum()}/{len(mask)}): {item['rule']}")
            continue
        if not allow_duplicates and _is_duplicate(mask, existing_masks):
            logger.debug(f"Duplicate rule skipped: {item['rule']}")
            continue

        w0, w1 = compute_optimal_leaf_values(residuals, mask)
        pred = np.where(mask == 1, w1, w0)
        mse = mean_squared_error(residuals, pred)

        logger.debug(
            f"  candidate: {item['rule']} | "
            f"cov={mask.sum()}/{len(mask)} | w0={w0:.4f} w1={w1:.4f} | MSE={mse:.6f}"
        )

        if mse < min_mse:
            min_mse = mse
            best_rule = item
            best_weights = (w0, w1)

    return best_rule, best_weights, min_mse


# ---------------------------------------------------------------------------
# GRAIL model
# ---------------------------------------------------------------------------

class GRAIL:
    """
    Gradient-boosted Rule Induction with LLM-guided hypothesis generation.

    The model is a weighted ensemble of first-order logic rules whose
    additive scores are passed through a sigmoid to obtain probabilities.

    Attributes:
        rules:   Ordered list of learned rule dicts (rule, explanation, w0, w1).
        F0:      Log-odds initialisation constant.
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.rules: List[Dict] = []
        self.F0: float = 0.0
        self._coverage_masks: List[np.ndarray] = []
        self._rng = np.random.default_rng(config.seed)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def fit_init(self, target_labels: np.ndarray):
        """
        Set F_0.  Call once before the first boosting step.

        If config.boosting.init_log_odds is True, uses the log-odds prior
        F_0 = log(n+/n-), which is the intercept term in logistic regression
        and the standard initialisation for gradient-boosted classifiers.
        Otherwise F_0 = 0 (equivalent to a 50/50 prior).
        """
        if self.config.boosting.init_log_odds:
            n_pos = target_labels.sum()
            n_neg = len(target_labels) - n_pos
            if n_pos > 0 and n_neg > 0:
                self.F0 = float(np.log(n_pos / n_neg))
            else:
                logger.warning("Cannot compute log-odds (one class is empty). Using F_0 = 0.")
                self.F0 = 0.0
            logger.info(f"F_0 = log({int(n_pos)}/{int(n_neg)}) = {self.F0:.4f}")
        else:
            self.F0 = 0.0
            logger.info("F_0 = 0.0")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_scores(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
    ) -> np.ndarray:
        """
        Raw additive log-odds scores F_t(x) for each example.

        F_t(x) = F_0 + η · Σ_k φ_k(x)
        """
        F = np.full(len(examples), self.F0, dtype=float)
        lr = self.config.boosting.learning_rate
        for rule in self.rules:
            F += lr * evaluator.apply_weighted_rule(
                rule["rule"], rule["w0"], rule["w1"], examples
            )
        return F

    def predict_proba(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
    ) -> np.ndarray:
        """Probability estimates P(y=1 | x) = σ(F_t(x))."""
        return expit(self.predict_scores(evaluator, examples))

    # ------------------------------------------------------------------
    # Pluggable sub-steps (override in subclasses for ablations/baselines)
    # ------------------------------------------------------------------

    def _sample_examples(
        self,
        bc: List[Dict],
        residuals: np.ndarray,
        target_labels: np.ndarray,
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Sample bottom clauses to show the LLM.

        sampling_strategy = "residual" (default):
            Positive examples are sampled proportional to softmax(r_i) —
            highest-residual missed positives first.
            Negative examples are sampled proportional to softmax(-r_i) —
            most confidently mislabelled negatives first.

        sampling_strategy = "uniform":
            Simple uniform random sampling (ablation baseline).
        """
        cfg = self.config.boosting
        n = cfg.sample_size // 2
        pos_idx = np.where(target_labels == 1)[0]
        neg_idx = np.where(target_labels == 0)[0]

        if cfg.sampling_strategy == "residual":
            pos_p = softmax(residuals[pos_idx])
            neg_p = softmax(-residuals[neg_idx])
        else:  # uniform
            pos_p = np.ones(len(pos_idx)) / len(pos_idx)
            neg_p = np.ones(len(neg_idx)) / len(neg_idx)

        sampled_pos = self._rng.choice(pos_idx, size=min(n, len(pos_idx)), replace=False, p=pos_p)
        sampled_neg = self._rng.choice(neg_idx, size=min(n, len(neg_idx)), replace=False, p=neg_p)

        logger.debug(
            f"Sampled {len(sampled_pos)} pos / {len(sampled_neg)} neg "
            f"(strategy={cfg.sampling_strategy})"
        )
        return [bc[i] for i in sampled_pos], [bc[i] for i in sampled_neg]

    def _propose_candidates(
        self,
        pos_bcs: List[Dict],
        neg_bcs: List[Dict],
        llm_client: Optional[LLMClient],
        domain_desc: Optional[str],
        library_text: str = "",
        prompt_label: Optional[str] = None,
    ) -> List[Dict]:
        """
        Generate candidate rules for this boosting step.

        Default implementation queries the LLM.
        Override in subclasses (e.g. RandomBoost) to replace the LLM.
        """
        cfg = self.config.boosting
        return llm_client.generate_rules(
            target=self.config.data.target,
            pos_bcs=pos_bcs,
            neg_bcs=neg_bcs,
            existing_rules=self.rules,
            domain_desc=domain_desc,
            n_candidates=cfg.n_candidates,
            max_retries=3,
            library_text=library_text,
            prompt_label=prompt_label,
            prompt_meta={"iteration": len(self.rules) + 1},
        )

    # ------------------------------------------------------------------
    # Boosting step
    # ------------------------------------------------------------------

    def step(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
        bc: List[Dict],
        target_labels: np.ndarray,
        llm_client: Optional[LLMClient] = None,
        domain_desc: Optional[str] = None,
        library_text: str = "",
    ) -> Optional[Dict]:
        """
        One gradient boosting iteration.

        1. Compute pseudo-residuals r_i = y_i - σ(F_{t-1}(x_i)).
        2. Sample positive and negative bottom clauses (strategy configurable).
        3. Propose n_candidates rules via _propose_candidates().
        4. Select the rule minimising MSE(r, φ(x)); store with leaf weights.
        5. Retry up to max_retries times if no valid rule is found.

        Args:
            library_text: Formatted auxiliary predicate library for the LLM
                prompt. Pass empty string to disable.

        Returns:
            The newly added rule dict, or None if all retries failed.
        """
        cfg = self.config.boosting

        # --- Compute residuals ---
        F = self.predict_scores(evaluator, examples)
        p = expit(F)
        residuals = target_labels - p

        logger.info(
            f"Step {len(self.rules) + 1}: "
            f"mean |r| = {float(np.abs(residuals).mean()):.4f}, "
            f"lr = {cfg.learning_rate}"
        )

        # --- Sample bottom clauses ---
        pos_bcs, neg_bcs = self._sample_examples(bc, residuals, target_labels)

        # --- Propose + select loop ---
        for retry in range(cfg.max_retries):
            candidates = self._propose_candidates(
                pos_bcs,
                neg_bcs,
                llm_client,
                domain_desc,
                library_text,
                prompt_label=f"iter_{len(self.rules)+1}_retry_{retry+1}",
            )

            if not candidates:
                logger.warning(f"No candidates returned (retry {retry + 1}/{cfg.max_retries})")
                continue

            best_rule, best_weights, min_mse = find_best_rule(
                candidates=candidates,
                evaluator=evaluator,
                examples=examples,
                residuals=residuals,
                existing_masks=self._coverage_masks,
                allow_duplicates=cfg.allow_duplicates,
            )

            if best_rule is not None:
                w0, w1 = best_weights
                best_rule.update({
                    "w0": w0,
                    "w1": w1,
                    "mse": float(min_mse),
                    "iteration": len(self.rules) + 1,
                })
                mask = evaluator.apply_rule(best_rule["rule"], examples)
                self._coverage_masks.append(mask)
                self.rules.append(best_rule)

                logger.info(
                    f"  → selected: {best_rule['rule']} | "
                    f"w0={w0:.4f}, w1={w1:.4f}, MSE={min_mse:.6f}, "
                    f"coverage={int(mask.sum())}/{len(examples)}"
                )
                return best_rule

            logger.warning(
                f"No valid rule from {len(candidates)} candidates "
                f"(retry {retry + 1}/{cfg.max_retries})"
            )

        logger.error(
            f"Failed to find a valid rule after {cfg.max_retries} retries — "
            f"iteration {len(self.rules) + 1} skipped."
        )
        return None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path):
        """Save model state (rules + initialisation constants) to JSON."""
        state = {
            "F0": self.F0,
            "learning_rate": self.config.boosting.learning_rate,
            "rules": self.rules,
        }
        Path(path).write_text(json.dumps(state, indent=2))
        logger.debug(f"Model saved → {path} ({len(self.rules)} rules)")

    def load(self, path: Path):
        """
        Load model state from JSON.

        Note: coverage masks are not persisted; duplicate detection is
        disabled for rules loaded from checkpoints (they are already selected).
        The masks are rebuilt lazily on the next step() call if needed.
        """
        state = json.loads(Path(path).read_text())
        self.F0 = float(state.get("F0", 0.0))
        self.rules = state.get("rules", [])
        # Coverage masks for loaded rules are unknown; reset to empty so new
        # rules are still checked for duplicates against each other.
        self._coverage_masks = []
        logger.info(
            f"Model loaded from {path}: F0={self.F0:.4f}, {len(self.rules)} rules"
        )

    @classmethod
    def from_checkpoint(cls, path: Path, config: ExperimentConfig) -> GRAIL:
        """Convenience constructor: create model and immediately load checkpoint."""
        model = cls(config)
        model.load(path)
        return model
