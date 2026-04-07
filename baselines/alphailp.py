"""
AlphaILP-inspired differentiable ILP baseline for relational learning.

Adapts the core differentiable clause induction approach from:
  "αILP: Thinking Visual Scenes as Differentiable Logic Programs"
  Shindo, Pfanschilling, Dhami & Kersting.
  Machine Learning Journal 2023 / IJCLR 2022.
  https://github.com/ml-research/alphailp

to purely relational (predicate logic) data without a neural perception module.

Core algorithm (following αILP §3 + NSFR forward-chaining architecture):
  1. Candidate generation: build a pool of K variable-ized clauses by
     F1-scored beam search over bottom-clause literals (same language bias
     as AlephILP/BoostSRL — no sequential covering, all clauses generated
     simultaneously).
  2. Coverage matrix: C ∈ {0,1}^{K×N}, C[k,n] = 1 iff clause k entails
     example n under the training BK (our RuleEvaluator already handles
     multi-hop chaining, so a single-pass Boolean evaluation captures
     full proof depth).
  3. Differentiable clause selection (matching the original NSFR InferModule):
       w = softmax(W)                        (clause-weight distribution)
       score_n = softor(w * C[:, n], γ)      (smooth max over weighted clauses)
     softor(x, γ) = γ · logsumexp(x / γ)    — differentiable OR (γ=0.01 in
     original paper for continuous neural outputs; γ=0.1 for binary coverage).
     When ANY high-weight clause covers an example, score → 1 (disjunctive
     semantics, faithful to the paper's InferModule + weight_sum + softor).
  4. End-to-end learning: minimise BCE(score, y) w.r.t. W via RMSprop.
  5. Prediction: use learned W on the test coverage matrix.

Adaptations for our relational (non-visual) setting:
  - No neural perception: ground atoms come directly from background knowledge.
  - Coverage C is Boolean (0/1), not a continuous neural similarity score.
  - Single-pass coverage replaces iterative T-step forward chaining, since our
    RuleEvaluator already resolves multi-hop chains during coverage evaluation.
  - We use a beam search clause generator instead of αILP's ClauseGenerator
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
import torch
import torch.nn as nn
import torch.nn.functional as F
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
# Differentiable soft-logic operations (matching torch_utils.py)
# ---------------------------------------------------------------------------

def _softor_np(xs: np.ndarray, gamma: float = 0.01) -> np.ndarray:
    """
    Smooth differentiable OR via scaled logsumexp (numpy version).

    Approximates max(xs) differentiably.  With γ → 0 this approaches hard max;
    with γ → ∞ it approaches mean.  Default γ=0.01 matches the original code.

    Args:
        xs:    shape (K, N) — soft truth values per clause (K) per example (N).
        gamma: temperature parameter.

    Returns:
        shape (N,) — combined truth value per example, clamped to [0, 1].
    """
    # logsumexp along clause axis (axis=0), numerically stable
    xs_scaled = xs / gamma
    max_val = xs_scaled.max(axis=0, keepdims=True)
    lse = gamma * (max_val.squeeze(0) + np.log(
        np.exp(xs_scaled - max_val).sum(axis=0) + 1e-30
    ))
    return np.clip(lse, 0.0, 1.0)


class _SoftorModule(nn.Module):
    """
    PyTorch module implementing softor-based clause combination, matching the
    original αILP InferModule's weight_sum + softor architecture.
    """

    def __init__(self, num_clauses: int, gamma: float = 0.01):
        super().__init__()
        self.gamma = gamma
        # Clause weight logits — softmax gives clause-importance distribution.
        # Matches original: self.W = nn.Parameter(torch.Tensor(...))
        self.W = nn.Parameter(torch.zeros(num_clauses))

    def forward(self, C: torch.Tensor) -> torch.Tensor:
        """
        Compute prediction scores for all examples.

        Args:
            C: (K, N) binary coverage matrix (float tensor)

        Returns:
            (N,) predicted probabilities in [0, 1]
        """
        w = F.softmax(self.W, dim=0)         # (K,) clause weights, sum to 1
        weighted = w.unsqueeze(1) * C         # (K, N)  w_k * C[k,n]
        # softor along clause dimension (axis 0):
        #   γ * logsumexp(weighted / γ, dim=0)
        scores = self.gamma * torch.logsumexp(
            weighted / self.gamma, dim=0      # (N,)
        )
        return scores.clamp(0.0, 1.0)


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
# Training (PyTorch, matching original RMSprop + BCE)
# ---------------------------------------------------------------------------

def _train_weights(
    C: np.ndarray,          # (K, N) binary coverage matrix
    y: np.ndarray,          # (N,) binary labels {0, 1}
    lr: float = 0.01,
    epochs: int = 500,
    gamma: float = 0.01,
    device: str = "cpu",
) -> Tuple[np.ndarray, float]:
    """
    Learn clause weights W via RMSprop on BCE loss, matching original αILP.

    Model:
        w = softmax(W)                         clause weight distribution
        score_n = softor(w * C[:, n], γ)        differentiable OR
        P(y=1 | x_n) = score_n                  (already in [0, 1])
        loss = BCE(P, y)

    Returns (W, gamma) where W ∈ R^K are learned logits.
    """
    K = C.shape[0]

    C_t = torch.tensor(C, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)

    model = _SoftorModule(K, gamma=gamma).to(device)
    # RMSprop matching the original training script
    optimizer = torch.optim.RMSprop(model.parameters(), lr=lr)
    bce = nn.BCELoss()

    model.train()
    for epoch in range(1, epochs + 1):
        scores = model(C_t)                                  # (N,)
        # Clamp away from 0/1 for numerical stability in BCE
        scores = scores.clamp(1e-7, 1.0 - 1e-7)
        loss = bce(scores, y_t)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % max(1, epochs // 5) == 0:
            logger.debug(
                "  AlphaILP epoch %d/%d  BCE=%.4f", epoch, epochs, loss.item()
            )

    W_np = model.W.detach().cpu().numpy()
    return W_np, gamma


# ---------------------------------------------------------------------------
# Legacy: numpy-only Adam training (kept for backward compatibility)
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
    Legacy: learn clause attention weights α and bias b via Adam on BCE loss.

    Model:  P(y=1 | x) = σ( softmax(α) · C[:, x]  +  b )

    Kept for backward compatibility.  The new default uses _train_weights
    which matches the original αILP architecture (softor + RMSprop, no bias).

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
    αILP-inspired differentiable ILP for relational data.

    Generates a fixed pool of candidate clauses, builds a coverage matrix,
    then learns clause weights end-to-end via softor + BCE + RMSprop
    (matching the original NSFR InferModule architecture).

    Args:
        pool_size:         Number of candidate clauses to generate (K).
        beam_width:        Beam width for clause pool generation.
        max_body_literals: Max body length in generated clauses.
        lr:                Optimizer learning rate (RMSprop, matching original).
        epochs:            Gradient descent epochs.
        gamma:             softor temperature (lower → closer to hard max).
                           Original uses 0.01 for continuous neural outputs;
                           0.1 works better with binary coverage matrices.
        l2:                L2 regularisation (legacy mode only).
        device:            PyTorch device ("cpu" or "cuda").
    """

    def __init__(
        self,
        pool_size: int = 20,
        beam_width: int = 5,
        max_body_literals: int = 3,
        lr: float = 0.01,
        epochs: int = 500,
        gamma: float = 0.1,
        l2: float = 1e-4,
        device: str = "cpu",
    ):
        self.pool_size = pool_size
        self.beam_width = beam_width
        self.max_body_literals = max_body_literals
        self.lr = lr
        self.epochs = epochs
        self.gamma = gamma
        self.l2 = l2
        self.device = device

        self.clauses: List[str] = []
        self.W: Optional[np.ndarray] = None   # learned clause weight logits
        self.gamma_: float = gamma             # stored γ for prediction
        self.train_prior: float = 0.5

        # Legacy attributes (populated for backward compatibility)
        self.alpha: Optional[np.ndarray] = None
        self.bias: float = 0.0

    def fit(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
        target_labels: np.ndarray,
        pos_bcs: List[Dict],
    ) -> None:
        """
        Generate clause pool, build coverage matrix, learn clause weights.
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
            self.W = np.array([])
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

        # Step 4: learn clause weights (softor + RMSprop, matching original)
        logger.info(
            f"AlphaILP: training weights (softor γ={self.gamma}, "
            f"lr={self.lr}, epochs={self.epochs}, RMSprop)…"
        )
        self.W, self.gamma_ = _train_weights(
            C, target_labels,
            lr=self.lr,
            epochs=self.epochs,
            gamma=self.gamma,
            device=self.device,
        )

        # Populate legacy attributes for backward compatibility
        self.alpha = self.W
        self.bias = 0.0

        # Log top clauses by learned weight
        w = softmax(self.W)
        top_idx = np.argsort(w)[::-1][:5]
        logger.info("Top clauses by learned weight:")
        for i in top_idx:
            logger.info(f"  weight={w[i]:.4f}  {self.clauses[i]}")

    def predict_proba(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
    ) -> np.ndarray:
        """
        Predict P(y=1) for each example using softor over weighted clause
        coverage (matching original NSFR inference architecture).

        P(y=1|x) = softor( softmax(W) * C_test[:, x],  γ )
        Fallback to training prior if no clauses were learned.
        """
        if not self.clauses or self.W is None or len(self.W) == 0:
            return np.full(len(examples), self.train_prior)

        C_test = _build_coverage_matrix(self.clauses, examples, evaluator)
        w = softmax(self.W)                                     # (K,)
        weighted = w[:, None] * C_test                          # (K, N)
        scores = _softor_np(weighted, gamma=self.gamma_)        # (N,)
        return scores.astype(np.float64)

    def rule_summary(self) -> List[Dict]:
        """Return clauses with their learned weights (softmax-normalised)."""
        if not self.clauses or self.W is None or len(self.W) == 0:
            return []
        w = softmax(self.W)
        return [
            {
                "rule": rule,
                "attention": float(w[i]),
                "alpha": float(self.W[i]),
            }
            for i, rule in enumerate(self.clauses)
        ]
