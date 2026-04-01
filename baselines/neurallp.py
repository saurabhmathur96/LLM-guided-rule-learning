"""
NeuralLP baseline for relational learning.

Yang et al. (2017) "Differentiable Learning of Logical Rules for
Knowledge Base Reasoning." NeurIPS 2017.
https://arxiv.org/abs/1702.08367

Adapts NeuralLP's chain-of-relation-matrices approach for binary
classification over relational background knowledge.

Algorithm (following Yang et al. §3):
  1. Parse background knowledge into binary relation matrices
     R_r ∈ {0,1}^{|E|×|E|}.  Multi-arity predicates pred(a0..ak) are
     decomposed into binary relations pred_i_j(a_i, a_j) for selected
     position pairs (following the path from compound/entity to properties).

  2. Enumerate rule chains — sequences of relation names (r1, r2, ..., rL)
     of length 1..max_depth.  Prune chains with zero support (no example
     has a nonzero chain score), keeping at most max_chains chains.

  3. For each training example, compute chain scores:
       For unary target active(X):
         score(chain_k, X) = sum_j [e_X^T R_{k1} R_{k2} ... R_{kL}]_j
                           = number of entities reachable from X via chain k
       For binary target advisedBy(X,Y):
         score(chain_k, X, Y) = e_X^T R_{k1} ... R_{kL} e_Y
     Build score matrix S ∈ R^{K×N}.

  4. Learn chain weights w ∈ R^K and bias b ∈ R via L2-regularised logistic
     regression (Adam optimiser):
       P(y=1|x_n) = σ(w · S_bin[:,n]  +  b)
       Loss = mean BCE(P, y)  +  λ·‖w‖²
     where S_bin = (S > 0) is the binarised score matrix.

     Deviation from original NeuralLP: Yang et al. use softmax(α) attention
     (constrained to sum to 1, non-negative weights).  This implementation
     uses unconstrained per-chain weights (logistic regression), allowing
     negative weights for chains that are anti-correlated with the target.
     This was necessary because softmax attention cannot distinguish equally
     informative chains (gradient vanishes) and cannot penalise anti-correlated
     chains.

  5. Predict: re-build R matrices from test facts, compute S_bin_test,
     return σ(w · S_bin_test + b).

Differences from the original NeuralLP:
  - NeuralLP learns weights PER STEP (α_r^{(t)} for each relation r at
    each depth t) and combines all depths differentiably.  Our implementation
    enumerates specific chains and learns one weight per chain, which is
    equivalent to the "rule attention" interpretation of NeuralLP's output.
  - No recurrent operator: we enumerate chains explicitly rather than using
    the TensorLog-style T-step operator.
  - Binary classification instead of knowledge graph completion.

Paper role:
  "NeuralLP" differentiable path-based baseline.  Contrasts with:
    GRAIL:    iterative LLM-guided boosting (symbolic + oracle)
    BoostSRL: functional gradient boosting (symbolic + exhaustive search)
    AlephILP: sequential covering (symbolic, non-differentiable)
    AlphaILP: fixed clause pool + softmax attention (clause-level)
  NeuralLP operates at the path/chain level directly in the KG structure,
  without symbolic clause generation.
"""

from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from itertools import product
from multiprocessing.pool import ThreadPool
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.sparse import csr_matrix, lil_matrix
from scipy.special import expit, softmax

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fact parsing
# ---------------------------------------------------------------------------

def _parse_fact(fact: str) -> Optional[Tuple[str, List[str]]]:
    """
    Parse a Prolog ground fact string into (predicate, [arg1, arg2, ...]).

    Handles nested terms (e.g. lists) by treating the whole nested structure
    as a single atom string.  Strips trailing '.'.  Returns None for rules
    (lines containing ':-') and non-ground facts (args containing uppercase
    letters or variables).
    """
    fact = fact.strip().rstrip(".")
    # Skip Prolog rules
    if ":-" in fact:
        return None
    m = re.match(r"^(\w+)\((.+)\)$", fact, re.DOTALL)
    if not m:
        return None
    pred = m.group(1)
    # Simple split on top-level commas only
    args_str = m.group(2)
    args = []
    depth = 0
    cur: List[str] = []
    for ch in args_str:
        if ch in "([":
            depth += 1
            cur.append(ch)
        elif ch in ")]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    return pred, args


def _is_numeric(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def _facts_to_triples(
    facts: List[str],
    add_inverses: bool = True,
) -> List[Tuple[str, str, str]]:
    """
    Convert a list of Prolog ground facts to binary triples (subj, rel, obj).

    Strategy per arity:
      arity 1: pred(X)       → (X, "is_pred", "pred_true")
      arity 2: pred(X, Y)    → (X, pred, Y)   [+ (Y, pred_inv, X) if add_inverses]
      arity 3: pred(A, B, C) → (A, pred, B)  +  (B, pred_2, C)
      arity 4: pred(A,B,C,D) → (A, pred, B)  +  (B, pred_2, C)  +  (C, pred_3, D)
      arity 5+:               → chain (A,B), (B,C), (C,D), (D,E)

    Numeric values are kept as entity strings (e.g. "22", "7").
    Floating-point values (charges, energies) are discretised into 5 bins
    to avoid entity explosion.

    add_inverses: if True, add reverse relation (Y, pred+"_inv", X) for
    arity-2 predicates so chains can traverse edges in both directions
    (essential for path-based reasoning, e.g. uncle = brother ∘ parent_inv).
    """
    triples: List[Tuple[str, str, str]] = []
    for fact in facts:
        parsed = _parse_fact(fact)
        if parsed is None:
            continue
        pred, args = parsed
        if not args:
            continue

        # Discretise floats
        clean: List[str] = []
        for a in args:
            if _is_numeric(a) and "." in a:
                v = float(a)
                if v < -1.0:
                    clean.append(pred + "_flt_vlow")
                elif v < -0.3:
                    clean.append(pred + "_flt_low")
                elif v < 0.0:
                    clean.append(pred + "_flt_mid_low")
                elif v < 0.3:
                    clean.append(pred + "_flt_mid_high")
                else:
                    clean.append(pred + "_flt_high")
            else:
                clean.append(a)

        n = len(clean)
        if n == 1:
            # Unary: X has property pred
            triples.append((clean[0], "is_" + pred, pred + "_true"))
        elif n == 2:
            triples.append((clean[0], pred, clean[1]))
            if add_inverses:
                triples.append((clean[1], pred + "_inv", clean[0]))
        else:
            # Chain through consecutive argument positions
            for i in range(n - 1):
                rel = pred if i == 0 else pred + f"_{i+1}"
                triples.append((clean[i], rel, clean[i + 1]))
                if add_inverses:
                    triples.append((clean[i + 1], rel + "_inv", clean[i]))

    return triples


# ---------------------------------------------------------------------------
# Matrix builder
# ---------------------------------------------------------------------------

def _build_matrices(
    triples: List[Tuple[str, str, str]],
    entity_idx: Optional[Dict[str, int]] = None,
    rel_idx: Optional[Dict[str, int]] = None,
) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, csr_matrix]]:
    """
    Build sparse adjacency matrices for each relation.

    If entity_idx / rel_idx are provided (e.g. from training), new entities /
    relations from test data are added dynamically.

    Returns (entity_idx, rel_idx, matrices) where matrices[rel] is a
    csr_matrix of shape (|E|, |E|).
    """
    if entity_idx is None:
        entity_idx = {}
    if rel_idx is None:
        rel_idx = {}

    # Collect edges per relation
    edges: Dict[str, List[Tuple[int, int]]] = defaultdict(list)

    def eidx(name: str) -> int:
        if name not in entity_idx:
            entity_idx[name] = len(entity_idx)
        return entity_idx[name]

    def ridx(name: str) -> int:
        if name not in rel_idx:
            rel_idx[name] = len(rel_idx)
        return rel_idx[name]

    for s, r, o in triples:
        ridx(r)   # ensure relation is registered even if no edges yet
        edges[r].append((eidx(s), eidx(o)))

    n_entities = len(entity_idx)
    matrices: Dict[str, csr_matrix] = {}
    for rel, edge_list in edges.items():
        rows = [e[0] for e in edge_list]
        cols = [e[1] for e in edge_list]
        data = np.ones(len(rows), dtype=np.float32)
        mat = csr_matrix(
            (data, (rows, cols)),
            shape=(n_entities, n_entities),
        )
        matrices[rel] = mat

    return entity_idx, rel_idx, matrices


def _resize_matrix(mat: csr_matrix, new_size: int) -> csr_matrix:
    """Expand a square csr_matrix to new_size × new_size (zero-padding)."""
    if mat.shape[0] == new_size:
        return mat
    old = mat.shape[0]
    # Build new matrix: same non-zeros, larger shape
    cx = mat.tocoo()
    return csr_matrix(
        (cx.data, (cx.row, cx.col)),
        shape=(new_size, new_size),
    )


# ---------------------------------------------------------------------------
# Chain enumeration and scoring
# ---------------------------------------------------------------------------

def _enumerate_chains(
    rel_names: List[str],
    max_depth: int,
    max_chains: int,
) -> List[Tuple[str, ...]]:
    """
    Enumerate all relation sequences of length 1..max_depth.
    Returns at most max_chains sequences (depth-first order).
    """
    chains: List[Tuple[str, ...]] = []
    for depth in range(1, max_depth + 1):
        for chain in product(rel_names, repeat=depth):
            chains.append(chain)
            if len(chains) >= max_chains:
                return chains
    return chains


def _prepare_matrices(
    matrices: Dict[str, csr_matrix],
    n_entities: int,
) -> Dict[str, csr_matrix]:
    """
    Return a view of matrices with each relation matrix resized/trimmed to
    exactly (n_entities, n_entities).  This is computed once per fit/predict
    call so that _score_chain never needs to resize inside its hot loop.
    """
    prepared: Dict[str, csr_matrix] = {}
    for rel, mat in matrices.items():
        if mat.shape[0] == n_entities:
            prepared[rel] = mat
        elif mat.shape[0] < n_entities:
            prepared[rel] = _resize_matrix(mat, n_entities)
        else:
            prepared[rel] = mat[:n_entities, :n_entities]
    return prepared


def _score_chain(
    chain: Tuple[str, ...],
    matrices: Dict[str, csr_matrix],
    start_vecs: csr_matrix,  # (n_examples, n_entities)
    target_vecs: Optional[csr_matrix],  # (n_examples, n_entities) or None
    n_entities: int,
) -> np.ndarray:
    """
    Compute chain scores for a batch of examples.

    start_vecs[i] = one-hot vector for the source entity of example i.
    target_vecs[i] = one-hot vector for target entity (binary target), or
                     None (unary target: score = sum over all reachable).

    Returns array of shape (n_examples,).

    Note: matrices should already be pre-sized to n_entities × n_entities
    (via _prepare_matrices) so no resize logic is needed here.
    """
    # Walk the chain: result = start_vecs · R_{r1} · R_{r2} · ... · R_{rL}
    result = start_vecs  # (n_examples, n_entities), sparse

    for rel in chain:
        mat = matrices.get(rel)
        if mat is None:
            # Relation not present → zero scores
            return np.zeros(start_vecs.shape[0], dtype=np.float32)
        # Safety: resize if matrices were not pre-sized
        ms = mat.shape[0]
        if ms != n_entities:
            mat = _resize_matrix(mat, n_entities) if ms < n_entities else mat[:n_entities, :n_entities]
        result = result.dot(mat)  # sparse @ sparse → sparse (or dense)

    # Convert once at the end
    if hasattr(result, "toarray"):
        arr = result.toarray()
    else:
        arr = np.asarray(result)

    if target_vecs is None:
        # Unary: sum over all endpoints
        scores = arr.sum(axis=1)
    else:
        # Binary: dot with target one-hot.
        # target_vecs may be a pre-converted dense ndarray (fast path from
        # fit/predict_proba) or still sparse (direct call); handle both.
        tgt = target_vecs.toarray() if hasattr(target_vecs, "toarray") else np.asarray(target_vecs)
        scores = (arr * tgt).sum(axis=1)

    return scores.astype(np.float32)


# ---------------------------------------------------------------------------
# Adam optimiser for attention weights
# ---------------------------------------------------------------------------

def _train_weights(
    S: np.ndarray,          # (K, N) binary score matrix
    y: np.ndarray,          # (N,) binary labels
    lr: float = 0.05,
    epochs: int = 500,
    l2: float = 1e-3,
) -> Tuple[np.ndarray, float]:
    """
    Learn chain weights w ∈ R^K and bias b ∈ R via L2-regularised logistic
    regression (Adam optimiser).

    P(y=1|n) = σ(w · S[:,n] + b)
    Loss = mean_n BCE(P_n, y_n) + l2 * ‖w‖²

    Unlike softmax attention, individual weights can be negative, allowing
    chains that are anti-correlated with the target to be down-weighted.

    Returns (weights, bias).
    """
    K, N = S.shape
    inv_N = 1.0 / N
    w = np.zeros(K, dtype=np.float64)
    b = np.log(y.mean() / (1 - y.mean() + 1e-9))  # initialise at log-odds

    # Adam state
    m_w = np.zeros(K)
    v_w = np.zeros(K)
    m_b = 0.0
    v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for t in range(1, epochs + 1):
        logit = w @ S + b                         # (N,)
        p = expit(logit)                          # (N,)
        e = p - y                                 # (N,)  residual

        # Gradients
        # Use matrix-vector product S @ e instead of broadcasting S * e[None,:]
        # to avoid allocating the full (K, N) temporary array.
        gw = S @ e * inv_N + l2 * w               # (K,) ∂L/∂w_k
        gb = e.mean()

        # Adam bias correction: 1 - beta^t
        bc1 = 1.0 - beta1 ** t
        bc2 = 1.0 - beta2 ** t

        # Adam update for w
        m_w = beta1 * m_w + (1 - beta1) * gw
        v_w = beta2 * v_w + (1 - beta2) * gw ** 2
        w -= lr * (m_w / bc1) / (np.sqrt(v_w / bc2) + eps)

        # Adam update for b
        m_b = beta1 * m_b + (1 - beta1) * gb
        v_b = beta2 * v_b + (1 - beta2) * gb ** 2
        b -= lr * (m_b / bc1) / (np.sqrt(v_b / bc2) + eps)

    return w, b


# ---------------------------------------------------------------------------
# Example parsing helpers
# ---------------------------------------------------------------------------

def _parse_example(example: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Parse an example string into (entity1, entity2_or_None).

    'active(d1)'           → ('d1',  None)
    'advisedBy(s1, p1)'   → ('s1',  'p1')
    """
    parsed = _parse_fact(example)
    if parsed is None:
        return None, None
    _, args = parsed
    if len(args) == 1:
        return args[0], None
    if len(args) >= 2:
        return args[0], args[1]
    return None, None


def _build_example_vecs(
    examples: List[str],
    entity_idx: Dict[str, int],
    n_entities: int,
) -> Tuple[csr_matrix, Optional[csr_matrix]]:
    """
    Build sparse start and target one-hot matrices from examples.

    Returns (start_vecs, target_vecs) where target_vecs is None for
    unary targets.
    """
    n = len(examples)
    e1_list, e2_list = [], []
    has_target = False

    for ex in examples:
        e1, e2 = _parse_example(ex)
        # Map unknown entities to a dedicated "unknown" index rather than
        # silently colliding with entity 0.
        unk = n_entities  # out-of-range index; will be zero in one-hot
        e1_list.append(entity_idx.get(e1, unk) if e1 else unk)
        if e2 is not None:
            e2_list.append(entity_idx.get(e2, unk) if e2 else unk)
            has_target = True
        else:
            e2_list.append(unk)

    # Start vectors: sparse one-hot (n, n_entities)
    # Unknown entities (unk = n_entities) are out-of-range and produce
    # an all-zero row (entity absent from the graph → chain score = 0).
    valid_s = [(r, c) for r, c in zip(range(n), e1_list) if c < n_entities]
    if valid_s:
        rs, cs = zip(*valid_s)
        start_vecs = csr_matrix(
            (np.ones(len(rs), dtype=np.float32), (list(rs), list(cs))),
            shape=(n, n_entities),
        )
    else:
        start_vecs = csr_matrix((n, n_entities), dtype=np.float32)

    if not has_target:
        return start_vecs, None

    valid_t = [(r, c) for r, c in zip(range(n), e2_list) if c < n_entities]
    if valid_t:
        rt, ct = zip(*valid_t)
        target_vecs = csr_matrix(
            (np.ones(len(rt), dtype=np.float32), (list(rt), list(ct))),
            shape=(n, n_entities),
        )
    else:
        target_vecs = csr_matrix((n, n_entities), dtype=np.float32)
    return start_vecs, target_vecs


# ---------------------------------------------------------------------------
# Chain → Prolog rule translation
# ---------------------------------------------------------------------------

def _chain_to_prolog(
    chain: Tuple[str, ...],
    head_pred: str,
    head_arity: int,
) -> str:
    """
    Convert a NeuralLP relation chain to a Prolog rule string.

    Chain semantics (Yang et al. 2017):
      binary  pred(A, B): A --r1--> V0 --r2--> ... --rL--> B
      unary   pred(A):    A --r1--> V0 --r2--> ... --rL--> _

    Relation name conventions (from _facts_to_triples):
      r_inv     → r(Y, X)  (inverse; swap argument order)
      is_pred   → pred(X)  (unary property; second arg is always pred_true)

    Examples:
      chain=("brother","parent"), head="uncle", arity=2
        → uncle(A, B) :- brother(A, V0), parent(V0, B)

      chain=("parent_inv","brother_inv"), head="uncle", arity=2
        → uncle(A, B) :- parent(V0, A), brother(B, V0)

      chain=("is_active",), head="active", arity=1
        → active(A) :- active(A)  [unary — identity]
    """
    L = len(chain)

    if head_arity >= 2:
        head_str = f"{head_pred}(A, B)"
        # A → V0 → V1 → … → V(L-2) → B
        vars_chain: List[str] = ["A"] + [f"V{i}" for i in range(L - 1)] + ["B"]
    else:
        head_str = f"{head_pred}(A)"
        # A → V0 → V1 → … → V(L-1)  (endpoint unconstrained)
        vars_chain = ["A"] + [f"V{i}" for i in range(L)]

    body_lits: List[str] = []
    for i, rel in enumerate(chain):
        src = vars_chain[i]
        dst = vars_chain[i + 1]

        if rel.endswith("_inv"):
            # Reversed edge: rel_inv(src, dst) = base_rel(dst, src)
            base = rel[:-4]
            body_lits.append(f"{base}({dst}, {src})")
        elif rel.startswith("is_"):
            # Unary property encoded as is_pred(X, pred_true)
            pred_name = rel[3:]
            body_lits.append(f"{pred_name}({src})")
        else:
            body_lits.append(f"{rel}({src}, {dst})")

    if not body_lits:
        return f"{head_str} :- true"
    return f"{head_str} :- {', '.join(body_lits)}"


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class NeuralLP:
    """
    NeuralLP-inspired differentiable rule learning via relation chain scoring.

    Learns weighted combination of relation chains (rule paths) for binary
    classification over relational background knowledge.
    """

    def __init__(
        self,
        max_depth: int = 3,
        max_chains: int = 200,
        min_support: int = 1,
        lr: float = 0.02,
        epochs: int = 500,
        l2: float = 1e-4,
    ):
        self.max_depth = max_depth
        self.max_chains = max_chains
        self.min_support = min_support
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2

        # Learned parameters
        self.weights_: Optional[np.ndarray] = None   # (K,) chain weights
        self.bias_: float = 0.0
        self.chains_: List[Tuple[str, ...]] = []

        # Stored for test-time scoring and rule formatting
        self._entity_idx: Dict[str, int] = {}
        self._rel_idx: Dict[str, int] = {}
        self._head_pred_: str = "unknown"
        self._head_arity_: int = 2

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        train_facts: List[str],
        examples: List[str],
        target_labels: np.ndarray,
        neg_facts: Optional[List[str]] = None,
    ) -> "NeuralLP":
        """
        Learn chain attention weights from training data.

        Parameters
        ----------
        train_facts   : list of Prolog ground fact strings from train BK
        examples      : list of example strings (same order as target_labels)
        target_labels : binary labels (1=positive, 0=negative)
        neg_facts     : additional BK facts for negative examples (optional)
        """
        all_facts = list(train_facts)
        if neg_facts:
            all_facts += list(neg_facts)

        # 0. Infer head predicate / arity from examples for Prolog rule formatting
        for ex in examples:
            parsed = _parse_fact(ex)
            if parsed is not None:
                self._head_pred_ = parsed[0]
                self._head_arity_ = len(parsed[1])
                break

        # 1. Parse facts to binary triples
        triples = _facts_to_triples(all_facts)
        logger.debug(f"NeuralLP: {len(triples)} binary triples from {len(all_facts)} facts")

        # 2. Build entity/relation indices and matrices
        self._entity_idx, self._rel_idx, matrices = _build_matrices(triples)
        n_entities = len(self._entity_idx)
        rel_names = list(matrices.keys())
        logger.info(
            f"NeuralLP: {n_entities} entities | {len(rel_names)} relations | "
            f"{len(examples)} examples"
        )

        # 3. Build example start/target vectors
        start_vecs, target_vecs = _build_example_vecs(
            examples, self._entity_idx, n_entities
        )

        # 4. Enumerate chains
        all_chains = _enumerate_chains(rel_names, self.max_depth, self.max_chains * 5)
        logger.debug(f"NeuralLP: {len(all_chains)} candidate chains before pruning")

        # Pre-size all matrices once so _score_chain avoids per-chain resizing.
        matrices_prepared = _prepare_matrices(matrices, n_entities)

        # Pre-convert sparse target_vecs to dense once; each _score_chain call
        # would otherwise call .toarray() redundantly on the same object.
        if target_vecs is not None:
            target_vecs_dense: Optional[np.ndarray] = target_vecs.toarray()
        else:
            target_vecs_dense = None

        # 5. Compute score matrix, prune zero-support chains.
        # Score chains in parallel: scipy sparse matmul releases the GIL so
        # threads genuinely overlap.  We chunk to allow early exit.
        n_workers = min(4, max(1, (os.cpu_count() or 1)))
        min_support = self.min_support

        def _score_and_filter(chain: Tuple[str, ...]) -> Optional[np.ndarray]:
            s = _score_chain(
                chain, matrices_prepared, start_vecs, target_vecs_dense, n_entities
            )
            if s.max() > 0 and (s > 0).sum() >= min_support:
                return s
            return None

        chain_scores: List[np.ndarray] = []
        kept_chains: List[Tuple[str, ...]] = []

        chunk_size = max(32, len(all_chains) // (n_workers * 4))
        with ThreadPool(processes=n_workers) as pool:
            for chunk_start in range(0, len(all_chains), chunk_size):
                if len(kept_chains) >= self.max_chains:
                    break
                chunk = all_chains[chunk_start: chunk_start + chunk_size]
                results = pool.map(_score_and_filter, chunk)
                for chain, s in zip(chunk, results):
                    if s is not None:
                        chain_scores.append(s)
                        kept_chains.append(chain)
                    if len(kept_chains) >= self.max_chains:
                        break

        if not kept_chains:
            logger.warning("NeuralLP: no chains with support ≥ min_support. "
                           "Using uniform prediction.")
            self.chains_ = []
            self.weights_ = np.array([])
            self.bias_ = 0.0
            return self

        logger.info(
            f"NeuralLP: {len(kept_chains)} chains after pruning "
            f"(max_depth={self.max_depth})"
        )

        S = np.stack(chain_scores, axis=0).astype(np.float64)  # (K, N)

        # Binarise: any nonzero chain score → 1 (chain reaches target from source).
        # This avoids column-normalisation artefacts where chains with large raw
        # scores (e.g. 4 reachable entities) dominate those with score=1.
        S_bin = (S > 0).astype(np.float64)

        # 6. Train chain weights via L2-regularised logistic regression
        weights, bias = _train_weights(
            S_bin, target_labels.astype(np.float64),
            lr=self.lr, epochs=self.epochs, l2=self.l2,
        )

        self.chains_ = kept_chains
        self.weights_ = weights
        self.bias_ = bias

        # Log top chains by |weight|
        top_k = min(5, len(kept_chains))
        top_idx = np.argsort(np.abs(weights))[::-1][:top_k]
        logger.info("Top chains by |weight|:")
        for idx in top_idx:
            chain_str = " → ".join(self.chains_[idx])
            logger.info(f"  weight={weights[idx]:+.4f}  {chain_str}")

        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict_proba(
        self,
        test_facts: List[str],
        examples: List[str],
    ) -> np.ndarray:
        """
        Predict P(positive | example) for test examples.

        Parameters
        ----------
        test_facts : list of Prolog ground fact strings from test BK
        examples   : list of test example strings
        """
        if self.weights_ is None or len(self.weights_) == 0:
            pos_rate = 0.5
            return np.full(len(examples), pos_rate, dtype=np.float32)

        # Build test matrices (reuse train entity/rel indices, extend as needed)
        triples = _facts_to_triples(list(test_facts))
        entity_idx_test = dict(self._entity_idx)  # copy, may extend
        _, _, matrices_test = _build_matrices(
            triples,
            entity_idx=entity_idx_test,
            rel_idx=dict(self._rel_idx),
        )
        n_entities = len(entity_idx_test)

        start_vecs, target_vecs = _build_example_vecs(
            examples, entity_idx_test, n_entities
        )

        # Pre-size matrices and densify target_vecs once (same as in fit).
        matrices_prepared = _prepare_matrices(matrices_test, n_entities)
        if target_vecs is not None:
            target_vecs_dense: Optional[np.ndarray] = target_vecs.toarray()
        else:
            target_vecs_dense = None

        # Score chains in parallel — chains are independent of each other.
        n_workers = min(4, max(1, (os.cpu_count() or 1)))

        def _score_one(chain: Tuple[str, ...]) -> np.ndarray:
            return _score_chain(
                chain, matrices_prepared, start_vecs, target_vecs_dense, n_entities
            )

        chain_scores: List[np.ndarray]
        with ThreadPool(processes=n_workers) as pool:
            chain_scores = pool.map(_score_one, self.chains_)

        S = np.stack(chain_scores, axis=0).astype(np.float64)  # (K, N)
        S_bin = (S > 0).astype(np.float64)

        logits = self.weights_ @ S_bin + self.bias_
        return expit(logits).astype(np.float32)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def rule_summary(self) -> List[Dict]:
        """
        Return learned rules sorted by |weight| descending.

        Output schema matches other baselines (AlephILP, BoostSRL, …):
          {"rule": "uncle(A, B) :- brother(A, V0), parent(V0, B)",
           "weight": 3.14}

        The Prolog rule is constructed from the chain via _chain_to_prolog,
        using the head predicate / arity stored during fit().
        """
        if self.weights_ is None or len(self.weights_) == 0:
            return []
        top_idx = np.argsort(np.abs(self.weights_))[::-1]
        return [
            {
                "rule": _chain_to_prolog(
                    self.chains_[i],
                    self._head_pred_,
                    self._head_arity_,
                ),
                "weight": float(self.weights_[i]),
            }
            for i in top_idx
        ]
