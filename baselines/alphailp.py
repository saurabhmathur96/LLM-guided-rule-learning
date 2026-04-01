"""
AlphaILP-inspired differentiable ILP baseline for relational learning.

Adapts the core differentiable clause induction approach from:
  "αlphaILP: Thinking Visual Scenes as Differentiable Logic Programs"
  Shindo, Pfanschilling, Dhami & Kersting.
  Machine Learning Journal 2022 / IJCLR 2022.
  https://github.com/ml-research/alphailp

to purely relational (predicate logic) data without a neural perception module.

Core algorithm (following αlphaILP §3):
  1. Candidate generation: build a pool of K variable-ized clauses by
     F1-scored beam search over bottom-clause literals (same language bias
     as AlephILP/BoostSRL — no sequential covering, all clauses generated
     simultaneously).
  2. Coverage matrix: C ∈ {0,1}^{K×N}, C[k,n] = 1 iff clause k entails example n
     under the training BK.
  3. Differentiable prediction (αlphaILP "soft clause selection"):
        P(y=1 | x_n) = σ( Σ_k softmax(α)_k · C[k,n]  +  b )
     The softmax over clause attention α forces a proper probability
     distribution over clauses (interpretable rule importance), matching
     αlphaILP's formulation for single-head binary classification.
  4. End-to-end learning: minimise BCE(P, y) w.r.t. α and b via Adam.
  5. Prediction: use learned α and b on the test coverage matrix.

Adaptations for our relational (non-visual) setting:
  - No neural perception: ground atoms come directly from background knowledge.
  - Coverage C is Boolean (0/1), not a continuous neural similarity score.
  - We use a beam search clause generator instead of αlphaILP's ClauseGenerator
    (which relies on mode declarations in Aleph format), adapting to our
    variable-ized bottom-clause approach.

Paper role:
  "Differentiable ILP" baseline — learns soft clause weights end-to-end via
  gradient descent on the full training set.  Contrasts with:
    GRAIL:    iterative LLM-guided boosting (sequential + oracle)
    BoostSRL: iterative residual-scored beam search (sequential + exhaustive)
    AlephILP: sequential covering (greedy, non-differentiable)
  If GRAIL outperforms AlphaILP, iterative LLM refinement is more sample-
  efficient than batch differentiable optimisation over a fixed clause pool.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import expit, softmax

from grail.evaluator import RuleEvaluator
from baselines.aleph_ilp import (
    _extract_candidate_literals,
    _get_coverage,
    _infer_head,
    _parse_atom,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Candidate clause pool generation
# ---------------------------------------------------------------------------

def _generate_clause_pool(
    head: str,
    candidate_literals: List[str],
    evaluator: RuleEvaluator,
    examples: List[str],
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    beam_width: int,
    max_body_literals: int,
    pool_size: int,
) -> List[str]:
    """
    Generate a pool of up to pool_size variable-ized clauses via F1-scored
    beam search (no sequential covering — generate all clauses simultaneously).

    Returns list of rule strings.
    """
    n_pos = int(pos_mask.sum())
    if n_pos == 0:
        return []

    init_mask = np.ones(len(examples), dtype=bool)
    beam: List[Tuple[List[str], np.ndarray]] = [([], init_mask)]

    # Accumulate (f1, rule_str, mask) for all non-degenerate clauses found.
    # Store the mask to avoid recomputing it during deduplication.
    all_clauses: List[Tuple[float, str, np.ndarray]] = []

    for _depth in range(max_body_literals):
        next_beam: List[Tuple[float, List[str], np.ndarray]] = []

        for body_lits, _parent_mask in beam:
            already_used = set(body_lits)

            for lit in candidate_literals:
                if lit in already_used:
                    continue

                new_lits = body_lits + [lit]
                rule_str = f"{head} :- {', '.join(new_lits)}"
                mask = _get_coverage(rule_str, examples, evaluator)

                tp = int((mask & pos_mask).sum())
                fp = int((mask & neg_mask).sum())
                fn = n_pos - tp

                if tp == 0:
                    continue  # covers no positives — discard

                n_cov = int(mask.sum())
                if n_cov == 0 or n_cov == len(examples):
                    # Degenerate: keep as beam building block, not as candidate
                    next_beam.append((np.inf, new_lits, mask))
                    continue

                # F1 score (Aleph default heuristic)
                denom = 2 * tp + fp + fn
                f1 = 2 * tp / denom if denom > 0 else 0.0

                all_clauses.append((f1, rule_str, mask))
                next_beam.append((f1, new_lits, mask))

        if not next_beam:
            break

        # Separate finite-F1 entries (discriminative) from degenerate ones
        # (np.inf — cover all or zero examples).  Non-degenerate entries always
        # take priority; degenerate entries only fill remaining beam slots.
        # Without this, even a small number of degenerate literals (e.g.
        # brother(V0,V1) which covers every example) would saturate the beam
        # with np.inf scores and prevent discriminative literals like
        # brother(A,V0) from advancing.
        non_degen = [(f, l, m) for f, l, m in next_beam if np.isfinite(f)]
        degen     = [(f, l, m) for f, l, m in next_beam if not np.isfinite(f)]
        non_degen.sort(key=lambda x: -x[0])
        # Fill beam: best non-degenerate first, then degenerate to pad
        combined = non_degen[:beam_width] + degen[:max(0, beam_width - len(non_degen))]
        beam = [(lits, m) for _, lits, m in combined[:beam_width]]

    if not all_clauses:
        return []

    # Deduplicate by (a) string identity and (b) coverage mask identity.
    # Different variable names (V1 vs V2) can produce structurally identical
    # rules with the same extension — keep only one representative.
    # Uses cached masks from beam search to avoid recomputing coverage.
    seen_strs: set = set()
    seen_mask_hashes: set = set()
    unique: List[Tuple[float, str]] = []

    for f1, rule_str, mask in sorted(all_clauses, key=lambda x: -x[0]):
        if rule_str in seen_strs:
            continue
        # O(1) coverage-mask dedup via hash (replaces O(n) array_equal scan)
        mask_hash = mask.data.tobytes()
        if mask_hash in seen_mask_hashes:
            continue
        seen_strs.add(rule_str)
        seen_mask_hashes.add(mask_hash)
        unique.append((f1, rule_str))
        if len(unique) >= pool_size:
            break

    logger.debug(
        f"Clause pool: {len(unique)} clauses "
        f"(F1 range [{unique[-1][0]:.3f}, {unique[0][0]:.3f}])"
    )
    return [r for _, r in unique]


# ---------------------------------------------------------------------------
# Coverage matrix
# ---------------------------------------------------------------------------

def _build_coverage_matrix(
    clauses: List[str],
    examples: List[str],
    evaluator: RuleEvaluator,
) -> np.ndarray:
    """
    Build binary coverage matrix C ∈ {0,1}^{K×N}.
    C[k, n] = 1 iff clause k covers example n.
    """
    K, N = len(clauses), len(examples)
    C = np.zeros((K, N), dtype=np.float32)
    for k, rule_str in enumerate(clauses):
        mask = _get_coverage(rule_str, examples, evaluator)
        C[k] = mask.astype(np.float32)
    return C


# ---------------------------------------------------------------------------
# Adam optimiser (pure numpy, no PyTorch dependency)
# ---------------------------------------------------------------------------

def _train_attention(
    C: np.ndarray,          # (K, N) binary coverage matrix
    y: np.ndarray,          # (N,) binary labels {0, 1}
    lr: float = 0.05,
    epochs: int = 500,
    l2: float = 1e-4,
    log_every: int = 100,
) -> Tuple[np.ndarray, float]:
    """
    Learn clause attention weights α and bias b via Adam on BCE loss.

    Model:  P(y=1 | x) = σ( softmax(α) · C[:, x]  +  b )

    This is the αlphaILP soft clause selection mechanism: softmax(α) is a
    probability distribution over clauses; b is an intercept.

    Returns (α, b) with α ∈ R^K, b ∈ R.
    """
    K = C.shape[0]
    alpha = np.zeros(K, dtype=np.float64)
    # Initialise bias at training log-odds (warm start)
    pos_rate = np.clip(y.mean(), 1e-6, 1 - 1e-6)
    bias = float(np.log(pos_rate / (1.0 - pos_rate)))

    # Adam moment estimates
    m_a, v_a = np.zeros(K), np.zeros(K)
    m_b, v_b = 0.0, 0.0
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    C64 = C.astype(np.float64)

    for t in range(1, epochs + 1):
        a = softmax(alpha)                       # (K,) ∈ [0,1], sums to 1
        logits = a @ C64 + bias                  # (N,)
        p = expit(logits)                        # (N,) ∈ (0,1)
        e = y.astype(np.float64) - p             # (N,) residuals

        # ∂L/∂a_j  =  −mean_n [ e_n · C[j,n] ]
        g_a = -np.mean(e[None, :] * C64, axis=1)   # (K,)

        # Softmax Jacobian:  ∂L/∂α_i  =  a_i · ( g_a_i − Σ_j a_j g_a_j )
        d_alpha = a * (g_a - float(np.dot(a, g_a))) + l2 * alpha

        # ∂L/∂b  =  −mean_n [ e_n ]
        d_bias = -float(np.mean(e))

        # Adam for α
        m_a = beta1 * m_a + (1.0 - beta1) * d_alpha
        v_a = beta2 * v_a + (1.0 - beta2) * d_alpha ** 2
        alpha -= lr * (m_a / (1.0 - beta1 ** t)) / (
            np.sqrt(v_a / (1.0 - beta2 ** t)) + eps_adam
        )

        # Adam for bias
        m_b = beta1 * m_b + (1.0 - beta1) * d_bias
        v_b = beta2 * v_b + (1.0 - beta2) * d_bias ** 2
        bias -= lr * (m_b / (1.0 - beta1 ** t)) / (
            np.sqrt(v_b / (1.0 - beta2 ** t)) + eps_adam
        )

        if log_every and t % log_every == 0:
            bce = -float(np.mean(
                y * np.log(p + 1e-15) + (1.0 - y) * np.log(1.0 - p + 1e-15)
            ))
            logger.debug(f"  Epoch {t:4d}/{epochs}: BCE={bce:.4f}  bias={bias:.3f}")

    return alpha, bias


# ---------------------------------------------------------------------------
# AlphaILP class
# ---------------------------------------------------------------------------

class AlphaILP:
    """
    αlphaILP-inspired differentiable ILP for relational data.

    Generates a fixed pool of candidate clauses, builds a coverage matrix,
    then learns soft clause-attention weights via Adam + BCE loss.

    Args:
        pool_size:         Number of candidate clauses to generate (K).
        beam_width:        Beam width for clause pool generation.
        max_body_literals: Max body length in generated clauses.
        lr:                Adam learning rate.
        epochs:            Gradient descent epochs.
        l2:                L2 regularisation on attention logits.
    """

    def __init__(
        self,
        pool_size: int = 20,
        beam_width: int = 5,
        max_body_literals: int = 3,
        lr: float = 0.05,
        epochs: int = 500,
        l2: float = 1e-4,
    ):
        self.pool_size = pool_size
        self.beam_width = beam_width
        self.max_body_literals = max_body_literals
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2

        self.clauses: List[str] = []
        self.alpha: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.train_prior: float = 0.5

    def fit(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
        target_labels: np.ndarray,
        pos_bcs: List[Dict],
    ) -> None:
        """
        Generate clause pool, build coverage matrix, learn attention.
        """
        n_pos = int((target_labels == 1).sum())
        n_neg = int((target_labels == 0).sum())
        self.train_prior = float(n_pos + 1) / float(n_pos + n_neg + 2)

        pos_mask = (target_labels == 1)
        neg_mask = (target_labels == 0)

        # Step 1: variable-ized language from BCs
        candidate_literals = _extract_candidate_literals(pos_bcs)
        head = _infer_head(examples, target_labels)

        logger.info(
            f"AlphaILP: {n_pos} pos / {n_neg} neg | "
            f"{len(candidate_literals)} variable-ized literals | "
            f"pool_size={self.pool_size} | beam_width={self.beam_width} | "
            f"max_body={self.max_body_literals}"
        )
        logger.info(f"Rule head template: {head}")

        # Step 2: generate clause pool
        self.clauses = _generate_clause_pool(
            head=head,
            candidate_literals=candidate_literals,
            evaluator=evaluator,
            examples=examples,
            pos_mask=pos_mask,
            neg_mask=neg_mask,
            beam_width=self.beam_width,
            max_body_literals=self.max_body_literals,
            pool_size=self.pool_size,
        )

        if not self.clauses:
            logger.warning("AlphaILP: empty clause pool — using prior only.")
            self.alpha = np.array([])
            return

        logger.info(f"AlphaILP: clause pool has {len(self.clauses)} clauses.")
        for i, c in enumerate(self.clauses[:5]):
            logger.info(f"  Pool[{i}]: {c}")
        if len(self.clauses) > 5:
            logger.info(f"  … ({len(self.clauses) - 5} more)")

        # Step 3: build coverage matrix
        C = _build_coverage_matrix(self.clauses, examples, evaluator)
        logger.info(
            f"AlphaILP: coverage matrix {C.shape} | "
            f"avg coverage={C.mean():.3f}"
        )

        # Step 4: learn attention weights
        logger.info(
            f"AlphaILP: training attention (lr={self.lr}, epochs={self.epochs})…"
        )
        self.alpha, self.bias = _train_attention(
            C, target_labels,
            lr=self.lr,
            epochs=self.epochs,
            l2=self.l2,
        )

        # Log top-3 clauses by learned attention
        a = softmax(self.alpha)
        top_idx = np.argsort(a)[::-1][:5]
        logger.info("Top clauses by learned attention:")
        for i in top_idx:
            logger.info(f"  attention={a[i]:.4f}  {self.clauses[i]}")

    def predict_proba(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
    ) -> np.ndarray:
        """
        Predict P(y=1) for each example.

        P(y=1|x) = σ( softmax(α) · C_test[:, x]  +  b )
        Fallback to training prior if no clauses were learned.
        """
        if not self.clauses or self.alpha is None or len(self.alpha) == 0:
            return np.full(len(examples), self.train_prior)

        C_test = _build_coverage_matrix(self.clauses, examples, evaluator)
        a = softmax(self.alpha)
        logits = a @ C_test + self.bias
        return expit(logits).astype(np.float64)

    def rule_summary(self) -> List[Dict]:
        """Return clauses with their learned attention weights."""
        if not self.clauses or self.alpha is None or len(self.alpha) == 0:
            return []
        a = softmax(self.alpha)
        return [
            {
                "rule": rule,
                "attention": float(a[i]),
                "alpha": float(self.alpha[i]),
            }
            for i, rule in enumerate(self.clauses)
        ]
