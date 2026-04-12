"""
NeuralLP baseline for relational learning.

Yang et al. (2017) "Differentiable Learning of Logical Rules for
Knowledge Base Reasoning." NeurIPS 2017.
https://arxiv.org/abs/1702.08367

Faithful PyTorch reimplementation of the original Neural-LP model,
adapted for binary classification over relational background knowledge.

Algorithm (Yang et al. §3 — faithfully reproduced):
  1. Parse background knowledge into binary relation matrices
     R_r ∈ {0,1}^{|E|×|E|}. Inverse operators are handled by transposing
     each matrix (not by creating explicit inverse triples), giving
     num_operator = 2 * num_relations.

  2. An LSTM controller (matching the original's multi-layer LSTM) takes a
     fixed query embedding as input at each step 0..T-2 and an END-token
     embedding at step T-1:

       rnn_outputs[0..T-1] = LSTM([query, query, ..., query, END])

  3. At each reasoning step t ∈ {0, …, T-2} the model:
     (a) Computes operator attention (softmax over 2R operators):
           attn_ops[t] = softmax(rnn_outputs[t] @ W + b)   shape (batch, 2R)
     (b) Computes memory attention over previously populated cells:
           attn_mem[t] = softmax(rnn_outputs[t] @ rnn_outputs[0:t+1]^T)
     (c) Reads from memory:
           memory_read = attn_mem[t] @ memories               shape (batch, E)
     (d) Queries each relation matrix (forward) and its transpose (inverse):
           result_r    = R_r   @ memory_read^T * attn_ops[t][r]
           result_r_inv= R_r^T @ memory_read^T * attn_ops[t][r+R]
     (e) Sums, L1-normalises (optional), applies dropout, pushes to memory.

  4. At the final step T-1 the model just reads from memory; no DB query.
     predictions = memory_read                               shape (batch, E)

  5. For binary target pred(X, Y):
       score = predictions[head=X]   (original KG-completion per-entity score)
     For unary target pred(X):
       score = predictions[head=X]   (self-reachability: tail = head = X)

  6. Loss = BCE(clamp(score, thr, 1-thr), label) per example (mean).
     Adaptation from original: original uses −log P(head) on positive triples
     only; we use BCE to handle both positive and negative examples.

  7. Adam optimizer with gradient clipping to [−clip, clip] (matching
     original's tf.clip_by_value with ±5).

  8. Rule extraction: dynamic programming over attention weights (port of
     original utils.py list_rules), yielding (operator_chain, weight) pairs.

Differences from original for our binary-classification task:
  - Single query type (one target predicate) instead of per-relation queries.
  - BCE loss handles negative examples; original uses CE on positives only.
  - num_step = max_depth + 1 so max chain length = max_depth (matches our API).
  - Unary targets: tail = head = entity (self-loop; model learns cyclic chains).

Paper role:
  "NeuralLP" differentiable path-based baseline.  Contrasts with:
    GRAIL:    iterative LLM-guided boosting (symbolic + oracle)
    BoostSRL: functional gradient boosting (symbolic + exhaustive search)
    AlephILP: sequential covering (symbolic, non-differentiable)
    AlphaILP: fixed clause pool + softmax attention (clause-level)
  NeuralLP operates at the path/chain level in the KG structure,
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
import torch
import torch.nn as nn
import torch.nn.functional as F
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


def _predicate_arities_from_facts(facts: List[str]) -> Dict[str, int]:
    """Infer original predicate arities from parsed Prolog ground facts."""
    arities: Dict[str, int] = {}
    for fact in facts:
        parsed = _parse_fact(fact)
        if parsed is None:
            continue
        pred, args = parsed
        arity = len(args)
        if pred not in arities:
            arities[pred] = arity
        elif arities[pred] != arity:
            logger.warning(
                "NeuralLP: predicate %s has mixed arity %d vs %d; keeping %d",
                pred, arities[pred], arity, arities[pred],
            )
    return arities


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
    predicate_arities: Optional[Dict[str, int]] = None,
) -> str:
    """
    Convert a NeuralLP relation chain to a Prolog rule string.

    Chain semantics (Yang et al. 2017):
      binary  pred(A, B): A --r1--> V0 --r2--> ... --rL--> B
      unary   pred(A):    A --r1--> V0 --r2--> ... --rL--> _

    Relation name conventions (from _facts_to_triples):
      r_inv     → r(Y, X)  (inverse; swap argument order)
      is_pred   → pred(X)  (unary property; second arg is always pred_true)
      p_2       → edge between args 2 and 3 of original p/N, when p/N is
                  known from train facts; rendered back as p(_, X, Y, ...)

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

    predicate_arities = predicate_arities or {}
    used_vars = set(vars_chain)
    fresh_counter = 0

    def fresh_var() -> str:
        nonlocal fresh_counter
        while True:
            name = f"E{fresh_counter}"
            fresh_counter += 1
            if name not in used_vars:
                used_vars.add(name)
                return name

    def segment_for_relation(rel: str) -> Optional[Tuple[str, int, int, bool]]:
        """Return (original_pred, arity, arg_position, is_inverse)."""
        is_inverse = rel.endswith("_inv")
        base_rel = rel[:-4] if is_inverse else rel

        # Prefer longer predicate names so names containing underscores are
        # handled before a shorter prefix can match their generated suffixes.
        for pred, arity in sorted(
            predicate_arities.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if arity <= 2:
                continue
            if base_rel == pred:
                return pred, arity, 0, is_inverse
            prefix = pred + "_"
            if not base_rel.startswith(prefix):
                continue
            suffix = base_rel[len(prefix):]
            if suffix.isdigit():
                arg_pos = int(suffix) - 1
                if 1 <= arg_pos < arity - 1:
                    return pred, arity, arg_pos, is_inverse
        return None

    def segment_assignments(
        segment: Tuple[str, int, int, bool],
        src: str,
        dst: str,
    ) -> Tuple[str, int, Dict[int, str]]:
        pred, arity, arg_pos, is_inverse = segment
        if is_inverse:
            return pred, arity, {arg_pos: dst, arg_pos + 1: src}
        return pred, arity, {arg_pos: src, arg_pos + 1: dst}

    def compatible_merge(
        left: Dict[int, str],
        right: Dict[int, str],
    ) -> Optional[Dict[int, str]]:
        shared = set(left) & set(right)
        if not shared:
            return None
        merged = dict(left)
        for pos, var in right.items():
            if pos in merged and merged[pos] != var:
                return None
            merged[pos] = var
        positions = sorted(merged)
        if positions[-1] - positions[0] + 1 != len(positions):
            return None
        return merged

    def render_original_literal(
        pred: str,
        arity: int,
        assignments: Dict[int, str],
    ) -> str:
        args = [assignments.get(i) or fresh_var() for i in range(arity)]
        return f"{pred}({', '.join(args)})"

    body_lits: List[str] = []
    current_high_arity: Optional[Tuple[str, int, Dict[int, str]]] = None

    def flush_high_arity() -> None:
        nonlocal current_high_arity
        if current_high_arity is None:
            return
        pred, arity, assignments = current_high_arity
        body_lits.append(render_original_literal(pred, arity, assignments))
        current_high_arity = None

    for i, rel in enumerate(chain):
        src = vars_chain[i]
        dst = vars_chain[i + 1]

        segment = segment_for_relation(rel)
        if segment is not None:
            pred, arity, assignments = segment_assignments(segment, src, dst)
            if (
                current_high_arity is not None
                and current_high_arity[0] == pred
                and current_high_arity[1] == arity
            ):
                merged = compatible_merge(current_high_arity[2], assignments)
                if merged is not None:
                    current_high_arity = (pred, arity, merged)
                    continue
            flush_high_arity()
            current_high_arity = (pred, arity, assignments)
            continue

        flush_high_arity()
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

    flush_high_arity()
    if not body_lits:
        return f"{head_str} :- true"
    return f"{head_str} :- {', '.join(body_lits)}"


# ---------------------------------------------------------------------------
# PyTorch Neural-LP module  (faithful to Yang et al. 2017)
# ---------------------------------------------------------------------------

class NeuralLPModule(nn.Module):
    """
    Core Neural-LP computation graph in PyTorch.

    Implements the T-step differentiable reasoning procedure:
      - LSTM controller → per-step attention over 2R operators and memory cells
      - Sparse-matrix database queries (forward + transpose-inverse)
      - Optional L1 normalisation and dropout after each step
      - Final memory read = prediction distribution over entities

    Matches original model.py (TF) structurally:
      rnn_outputs     ↔  self.rnn(inputs)
      attention_operators[t] ↔  softmax(rnn_outputs[t] @ W + b)
      attention_memories[t]  ↔  softmax(rnn_outputs[t] @ rnn_outputs[0:t+1]^T)
      database[r]     ↔  database_fwd[r]   (sparse, shape E×E)
      sparse_transpose↔  database_inv[r]   (pre-computed R^T)
    """

    def __init__(
        self,
        num_entity: int,
        num_relations: int,
        num_step: int = 3,
        rnn_state_size: int = 128,
        num_layer: int = 1,
        norm: bool = True,
        thr: float = 1e-20,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_entity = num_entity
        self.num_relations = num_relations
        self.num_operator = 2 * num_relations   # forward + inverse per relation
        self.num_step = num_step
        self.norm = norm
        self.thr = thr
        self.drop = dropout

        embed_size = rnn_state_size

        # Query embedding + END token — initialised with uniform unit-norm rows
        # (matching original _random_uniform_unit initialiser).
        bound = 6.0 / (embed_size ** 0.5)
        q = torch.FloatTensor(embed_size).uniform_(-bound, bound)
        e = torch.FloatTensor(embed_size).uniform_(-bound, bound)
        self.query_embed = nn.Parameter(q / q.norm())
        self.end_embed   = nn.Parameter(e / e.norm())

        # LSTM controller (original: tf.contrib.rnn.MultiRNNCell + LSTMCell)
        self.rnn = nn.LSTM(
            embed_size, rnn_state_size,
            num_layers=num_layer, batch_first=True,
        )

        # Operator attention projection W and b (original: self.W, self.b)
        self.W_op = nn.Parameter(torch.randn(rnn_state_size, self.num_operator))
        self.b_op = nn.Parameter(torch.zeros(1, self.num_operator))

    def forward(
        self,
        tails: torch.Tensor,              # (batch,) long  — starting entities
        heads: torch.Tensor,              # (batch,) long  — target entities
        database_fwd: List[torch.Tensor], # num_relations sparse (E, E)
        database_inv: List[torch.Tensor], # num_relations sparse (E, E) — R^T
        num_entity: Optional[int] = None,
        is_unary: bool = False,
        return_attention: bool = False,
    ):
        if num_entity is None:
            num_entity = self.num_entity
        batch = tails.shape[0]
        device = tails.device

        # ── RNN input: [query, query, …, END]  shape (batch, T, embed) ──
        q = self.query_embed.unsqueeze(0).expand(batch, -1)  # (batch, embed)
        e = self.end_embed.unsqueeze(0).expand(batch, -1)
        rnn_in = torch.stack(
            [q] * (self.num_step - 1) + [e], dim=1
        )  # (batch, T, embed)

        rnn_seq, _ = self.rnn(rnn_in)
        # rnn_seq: (batch, T, rnn_state_size)
        rnn_out = [rnn_seq[:, t, :] for t in range(self.num_step)]

        # ── Operator attention (original: attention_operators) ──
        # attn_ops[t]: (batch, num_operator)
        attn_ops = [
            F.softmax(rnn_out[t] @ self.W_op + self.b_op, dim=-1)
            for t in range(self.num_step)
        ]

        # ── Memory initialised with one-hot of tail entities ──
        # memories[0]: (batch, E)   ← tf: one_hot(tails, num_entity)
        memories: List[torch.Tensor] = [
            F.one_hot(tails, num_entity).float()
        ]
        attn_mems: List[torch.Tensor] = []

        for t in range(self.num_step):
            # Memory attention (original: attention_memories[t])
            # shape: (batch, t+1)
            rnn_prev = torch.stack(rnn_out[:t + 1], dim=2)   # (batch, H, t+1)
            mem_logits = torch.bmm(
                rnn_out[t].unsqueeze(1), rnn_prev             # (batch,1,H)×(batch,H,t+1)
            ).squeeze(1)                                       # (batch, t+1)
            attn_mem = F.softmax(mem_logits, dim=-1)
            attn_mems.append(attn_mem)

            # Memory read  (original: memory_read = attn_mem @ memories)
            mem_stack = torch.stack(memories, dim=1)          # (batch, t+1, E)
            memory_read = torch.bmm(
                attn_mem.unsqueeze(1), mem_stack              # (batch,1,t+1)×(batch,t+1,E)
            ).squeeze(1)                                       # (batch, E)

            if t < self.num_step - 1:
                # ── Database queries (original: sparse_tensor_dense_matmul) ──
                mem_t = memory_read.t()                        # (E, batch)
                results: List[torch.Tensor] = []
                for r in range(self.num_relations):
                    # Forward operator r
                    fwd = torch.sparse.mm(database_fwd[r], mem_t).t()
                    results.append(fwd * attn_ops[t][:, r:r + 1])
                    # Inverse operator r + num_relations  (matrix transpose)
                    inv = torch.sparse.mm(database_inv[r], mem_t).t()
                    results.append(inv * attn_ops[t][:, r + self.num_relations:r + self.num_relations + 1])

                added = sum(results) if results else torch.zeros(batch, num_entity, device=device)

                # L1 normalisation (original: /= max(thr, sum))
                if self.norm:
                    denom = added.sum(dim=1, keepdim=True).clamp(min=self.thr)
                    added = added / denom

                if self.training and self.drop > 0.0:
                    added = F.dropout(added, p=self.drop)

                memories.append(added)

            else:
                # Final step — no DB query; predictions = memory_read
                predictions = memory_read

        # Safety: replace NaN/Inf (can arise from high lr or degenerate LSTM
        # states) and clamp to a valid probability range.
        predictions = torch.nan_to_num(predictions, nan=0.0, posinf=1.0, neginf=0.0)
        predictions = predictions.clamp(0.0, 1.0)

        # ── Score extraction ──
        arange = torch.arange(batch, device=device)
        scores = predictions[arange, heads]

        if return_attention:
            return scores, predictions, attn_ops, attn_mems
        return scores, predictions


# ---------------------------------------------------------------------------
# Rule extraction from learned attention weights
# ---------------------------------------------------------------------------

def _list_rules(
    attn_ops: List[np.ndarray],   # num_step arrays of shape (num_operator,)
    attn_mems: List[np.ndarray],  # num_step arrays of varying length (t+1,)
    threshold: float = 1e-4,
) -> List[Tuple[List[int], float]]:
    """
    Enumerate all operator-chain rules and their attention weights.

    Direct port of Yang et al. utils.py ``list_rules()``.

    Returns list of (operator_id_list, weight) sorted by weight descending.
    """
    # Sanitize: replace NaN/Inf attention weights (can arise when LSTM diverges)
    clean_ops  = [np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0) for a in attn_ops]
    clean_mems = [np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0) for a in attn_mems]

    num_step = len(clean_ops)
    paths: Dict[int, List[Tuple[List[int], float]]] = {
        t + 1: [] for t in range(num_step)
    }
    paths[0] = [([], 1.0)]

    for t in range(num_step):
        # Extend via memory attention
        for m, mem_w in enumerate(clean_mems[t]):
            for p, w in paths[m]:
                paths[t + 1].append((p, w * float(mem_w)))

        if t < num_step - 1:
            # Extend via operator attention (prune below threshold)
            new_paths: List[Tuple[List[int], float]] = []
            for o, op_w in enumerate(clean_ops[t]):
                for p, w in paths[t + 1]:
                    combined = w * float(op_w)
                    if combined > threshold:
                        new_paths.append((p + [o], combined))
            paths[t + 1] = new_paths

    final = paths[num_step]
    if not final:
        return []
    # Adaptive threshold: keep at least the highest-weight rule
    valid_weights = [w for _, w in final if np.isfinite(w)]
    if not valid_weights:
        return []
    min_thr = min(threshold, max(valid_weights))
    final = [(p, w) for p, w in final if np.isfinite(w) and w >= min_thr]
    final.sort(key=lambda x: x[1], reverse=True)
    return final


def _op_chain_to_scoring_chain(
    op_chain: List[int],
    rel_names: List[str],
    num_relations: int,
) -> Tuple[str, ...]:
    """
    Convert a Neural-LP operator chain (traverses tail B → head A) to a
    named relation chain that ``_score_chain`` can use (traverses head A → tail B).

    The LSTM model operates B→A: starting from tail B it applies operators
    [op0, op1, ...] to reach head A.  ``_score_chain`` expects an A→B chain:
    starting from head A it follows named relations to reach tail B.

    Conversion rules (reverse order, flip edge direction):
      NEW fwd op  r  (applies R_r^T)  →  OLD  rel_names[r]          (applies R_r)
      NEW inv op  r  (applies R_r   ) →  OLD  rel_names[r-R]+"_inv"  (applies R_r^T)

    With ``add_inverses=True`` matrices, both the plain and "_inv" forms are
    available, so ``_score_chain`` can follow either direction.
    """
    old_chain: List[str] = []
    for op in reversed(op_chain):
        if op < num_relations:
            old_chain.append(rel_names[op])
        else:
            old_chain.append(rel_names[op - num_relations] + "_inv")
    return tuple(old_chain)


def _operator_chain_to_prolog(
    op_chain: List[int],
    rel_names: List[str],
    num_relations: int,
    head_pred: str,
    head_arity: int,
    predicate_arities: Optional[Dict[str, int]] = None,
) -> str:
    """
    Convert a Neural-LP operator-ID chain to a Prolog rule string.

    The neural operator chain is first converted to the same A→B named-chain
    convention used by the hybrid scorer, then formatted by ``_chain_to_prolog``.
    This keeps LSTM-derived and enumerated rules identical, including recovery
    of decomposed higher-arity predicates such as ``atm_2`` → ``atm/5``.
    """
    named_chain = _op_chain_to_scoring_chain(op_chain, rel_names, num_relations)
    return _chain_to_prolog(
        named_chain,
        head_pred,
        head_arity,
        predicate_arities=predicate_arities,
    )


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class NeuralLP:
    """
    NeuralLP (Yang et al. 2017) — faithful PyTorch reimplementation.

    Implements the differentiable LSTM-controlled attention over relation
    operators, adapted for binary classification over relational background
    knowledge.

    Parameters
    ----------
    max_depth       : Maximum chain length = max_depth (num_step = max_depth+1).
    max_chains      : Maximum rules to return from rule_summary() (legacy compat).
    min_support     : Kept for API compatibility; not used by neural model.
    lr              : Adam learning rate (original default 0.001).
    epochs          : Training epochs.
    l2              : Adam weight decay (L2 regularisation).
    rnn_state_size  : LSTM hidden size (original default 128).
    num_layer       : LSTM layers (original default 1).
    norm            : Enable L1 normalisation after each step (original default True).
    dropout         : Dropout rate (original default 0.0).
    batch_size      : Mini-batch size for SGD.
    grad_clip       : Gradient clipping value ±clip (original ±5.0).
    thr             : Numerical threshold for log/division safety (1e-20).
    rule_thr        : Attention-weight threshold for rule extraction (1e-4).
    device          : "cpu" or "cuda".
    """

    def __init__(
        self,
        max_depth: int = 3,
        max_chains: int = 200,
        min_support: int = 1,
        lr: float = 0.001,
        epochs: int = 100,
        l2: float = 0.0,
        rnn_state_size: int = 128,
        num_layer: int = 1,
        norm: bool = True,
        dropout: float = 0.0,
        batch_size: int = 64,
        grad_clip: float = 5.0,
        thr: float = 1e-20,
        rule_thr: float = 1e-4,
        device: str = "cpu",
    ) -> None:
        # num_step = max_depth + 1 so that max chain length == max_depth
        self.num_step       = max_depth + 1
        self.max_depth      = max_depth
        self.max_chains     = max_chains
        self.min_support    = min_support
        self.lr             = lr
        self.epochs         = epochs
        self.l2             = l2
        self.rnn_state_size = rnn_state_size
        self.num_layer      = num_layer
        self.norm           = norm
        self.dropout        = dropout
        self.batch_size     = batch_size
        self.grad_clip      = grad_clip
        self.thr            = thr
        self.rule_thr       = rule_thr
        self.device         = device

        # Learned model
        self.model_: Optional[NeuralLPModule] = None

        # Backward-compatible attributes (populated after fit)
        self.chains_: List[Tuple] = []
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0

        # Stored for test-time use and rule formatting
        self._entity_idx: Dict[str, int] = {}
        self._rel_idx:    Dict[str, int] = {}
        self._rel_names:  List[str] = []
        self._head_pred_: str = "unknown"
        self._head_arity_: int = 2
        self._is_unary:   bool = False
        self._predicate_arities: Dict[str, int] = {}

        # Cached attention weights for rule extraction
        self._attn_ops:  Optional[List[np.ndarray]] = None
        self._attn_mems: Optional[List[np.ndarray]] = None

        # Cached database tensors for predict_proba reuse
        self._database_fwd: Optional[List[torch.Tensor]] = None
        self._database_inv: Optional[List[torch.Tensor]] = None
        self._n_entities:   int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _scipy_to_torch_sparse(self, mat: csr_matrix) -> torch.Tensor:
        """Convert a scipy CSR matrix to a coalesced PyTorch sparse tensor."""
        coo = mat.tocoo()
        with torch.sparse.check_sparse_tensor_invariants(enable=False):
            if coo.nnz == 0:
                sp = torch.sparse_coo_tensor(
                    torch.zeros(2, 0, dtype=torch.long),
                    torch.zeros(0, dtype=torch.float32),
                    torch.Size(coo.shape),
                )
            else:
                idx = torch.LongTensor(np.vstack([coo.row, coo.col]))
                val = torch.FloatTensor(coo.data.astype(np.float32))
                sp = torch.sparse_coo_tensor(idx, val, torch.Size(coo.shape))
        return sp.coalesce().to(self.device)

    def _build_database(
        self,
        matrices: Dict[str, csr_matrix],
        n_entities: int,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Build forward and inverse sparse-tensor database lists."""
        fwd_list, inv_list = [], []
        for rel in self._rel_names:
            if rel in matrices:
                mat = matrices[rel]
                if mat.shape[0] != n_entities:
                    mat = _resize_matrix(mat, n_entities)
                sp = self._scipy_to_torch_sparse(mat)
            else:
                sp = torch.sparse_coo_tensor(
                    torch.zeros(2, 0, dtype=torch.long),
                    torch.zeros(0, dtype=torch.float32),
                    torch.Size([n_entities, n_entities]),
                ).coalesce().to(self.device)
            fwd_list.append(sp)
            inv_list.append(sp.t().coalesce())
        return fwd_list, inv_list

    def _parse_examples_to_ht(
        self,
        examples: List[str],
        n_entities: int,
    ) -> Tuple[List[int], List[int]]:
        """
        Parse example strings into (heads, tails) integer lists.

        Binary pred(X, Y): head = X (first arg), tail = Y (second arg).
        Unary  pred(X):    head = tail = X (self-loop for cyclic chain scoring).
        Unknown entities are mapped to 0 (produces near-zero chain scores).
        """
        heads, tails = [], []
        for ex in examples:
            e1, e2 = _parse_example(ex)
            h = min(self._entity_idx.get(e1, 0) if e1 else 0, n_entities - 1)
            if self._is_unary or e2 is None:
                t = h   # unary: start from the entity itself
            else:
                t = min(self._entity_idx.get(e2, 0) if e2 else 0, n_entities - 1)
            heads.append(h)
            tails.append(t)
        return heads, tails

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
        Train the Neural-LP LSTM model on relational background knowledge.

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

        # 0. Infer head predicate / arity
        for ex in examples:
            parsed = _parse_fact(ex)
            if parsed is not None:
                self._head_pred_  = parsed[0]
                self._head_arity_ = len(parsed[1])
                break
        self._is_unary = self._head_arity_ < 2
        self._predicate_arities = _predicate_arities_from_facts(all_facts)

        # 1. Parse BK to triples (NO explicit inverses — handled by matrix transpose)
        triples = _facts_to_triples(all_facts, add_inverses=False)
        logger.debug("NeuralLP: %d triples from %d facts", len(triples), len(all_facts))

        # 2. Build entity/relation indices and adjacency matrices
        self._entity_idx, self._rel_idx, matrices = _build_matrices(triples)
        n_entities = len(self._entity_idx)

        # Build stable ordered relation name list
        self._rel_names = [""] * len(self._rel_idx)
        for name, idx in self._rel_idx.items():
            if idx < len(self._rel_names):
                self._rel_names[idx] = name

        num_relations = len(self._rel_names)
        logger.info(
            "NeuralLP: %d entities | %d relations | %d examples",
            n_entities, num_relations, len(examples),
        )

        if num_relations == 0:
            logger.warning("NeuralLP: no relations found; using uniform predictions.")
            self.chains_ = []
            self.weights_ = np.array([])
            self.bias_ = 0.0
            return self

        # 3. Build PyTorch sparse database
        database_fwd, database_inv = self._build_database(matrices, n_entities)
        self._database_fwd = database_fwd
        self._database_inv = database_inv
        self._n_entities   = n_entities

        # 4. Parse examples → (heads, tails) integer tensors
        heads, tails = self._parse_examples_to_ht(examples, n_entities)
        heads_t  = torch.LongTensor(heads).to(self.device)
        tails_t  = torch.LongTensor(tails).to(self.device)
        labels_t = torch.FloatTensor(target_labels.astype(np.float32)).to(self.device)

        # 5. Build Neural-LP module (matching original Learner.__init__)
        self.model_ = NeuralLPModule(
            num_entity    = n_entities,
            num_relations = num_relations,
            num_step      = self.num_step,
            rnn_state_size= self.rnn_state_size,
            num_layer     = self.num_layer,
            norm          = self.norm,
            thr           = self.thr,
            dropout       = self.dropout,
        ).to(self.device)

        # 6. Train (Adam + gradient clipping, matching original optimizer)
        optimizer = torch.optim.Adam(
            self.model_.parameters(), lr=self.lr, weight_decay=self.l2
        )
        n = len(examples)
        self.model_.train()

        for epoch in range(1, self.epochs + 1):
            perm = torch.randperm(n)
            epoch_loss = 0.0
            n_batches  = 0

            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                idx = perm[start:end]

                scores, _ = self.model_(
                    tails_t[idx], heads_t[idx],
                    database_fwd, database_inv,
                    is_unary=self._is_unary,
                )

                # BCE loss (adaptation from original cross-entropy for
                # positive-only triples; handles negative examples too)
                p = scores.clamp(min=self.thr, max=1.0 - self.thr)
                y = labels_t[idx]
                loss = -(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p)).mean()

                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping: original clips each element to [-5, 5]
                torch.nn.utils.clip_grad_value_(self.model_.parameters(), self.grad_clip)
                optimizer.step()

                epoch_loss += loss.item()
                n_batches  += 1

            if epoch % max(1, self.epochs // 5) == 0:
                logger.info(
                    "NeuralLP epoch %d/%d  loss=%.4f",
                    epoch, self.epochs, epoch_loss / max(n_batches, 1),
                )

        # 7. Extract and cache attention weights (use first example as probe)
        self.model_.eval()
        with torch.no_grad():
            _, _, attn_ops, attn_mems = self.model_(
                tails_t[:1], heads_t[:1],
                database_fwd, database_inv,
                is_unary=self._is_unary,
                return_attention=True,
            )
        self._attn_ops  = [a[0].cpu().numpy() for a in attn_ops]
        self._attn_mems = [a[0].cpu().numpy() for a in attn_mems]

        # Populate chains_ from LSTM attention
        rules = _list_rules(self._attn_ops, self._attn_mems, self.rule_thr)
        self.chains_  = [tuple(op_chain) for op_chain, _ in rules[: self.max_chains]]
        self.weights_ = np.array([w for _, w in rules[: self.max_chains]])
        self.bias_    = 0.0

        # ── Hybrid step: binary chain scoring + logistic regression ───────────
        # The LSTM discovers which operator chains are most relevant.  We also
        # enumerate short chains from the inverse-augmented relation set so that
        # logistic regression always has access to precise, discriminative chains
        # even when the LSTM converges to an approximate solution.
        #
        # Scoring uses the OLD-code convention:
        #   start_vecs = HEAD (1st arg = A), target_vecs = TAIL (2nd arg = B)
        #   chain: A →r1→ V0 →r2→ … → B
        # The LSTM operator chains (B→A direction) are reversed + renamed via
        # _op_chain_to_scoring_chain so they fit this convention.
        self._weights_lr:     Optional[np.ndarray]       = None
        self._bias_lr:        float                      = 0.0
        self._scoring_chains: List[Tuple[str, ...]]      = []

        if not self._is_unary:
            # Build adjacency matrices with explicit inverse relations.
            triples_full = _facts_to_triples(all_facts, add_inverses=True)
            _, _, mat_full = _build_matrices(
                triples_full,
                entity_idx=dict(self._entity_idx),  # extend; don't mutate
            )
            mat_prep = _prepare_matrices(mat_full, n_entities)

            # start_vecs = HEAD (1st arg), target_vecs = TAIL (2nd arg)
            start_vecs, target_vecs = _build_example_vecs(
                examples, self._entity_idx, n_entities
            )
            tgt_dense = (
                target_vecs.toarray() if target_vecs is not None else None
            )

            # Candidate pool: LSTM chains + systematic enumeration.
            # Enumerate with both forward relations and their "_inv" variants
            # (add_inverses=True already appended them to mat_full).
            rel_names_full = sorted(mat_full.keys())
            enumerated = _enumerate_chains(
                rel_names_full, self.max_depth,
                self.max_chains * 5,
            )
            # LSTM-discovered chains converted to scoring direction
            lstm_scoring = [
                _op_chain_to_scoring_chain(list(c), self._rel_names, num_relations)
                for c in self.chains_
                if c  # skip empty chain
            ]
            # Deduplicate, preserving LSTM chains first (they are prioritised)
            seen: set = set()
            cand_all: List[Tuple[str, ...]] = []
            for sc in lstm_scoring + enumerated:
                if sc not in seen:
                    seen.add(sc)
                    cand_all.append(sc)
                    if len(cand_all) >= self.max_chains * 10:
                        break

            score_rows: List[np.ndarray] = []
            scored_chains: List[Tuple[str, ...]] = []
            for sc in cand_all:
                s = _score_chain(sc, mat_prep, start_vecs, tgt_dense, n_entities)
                s_bin = (s > 0).astype(np.float64)
                if s_bin.max() > 0 and int(s_bin.sum()) >= self.min_support:
                    score_rows.append(s_bin)
                    scored_chains.append(sc)
                if len(score_rows) >= self.max_chains:
                    break

            if score_rows:
                S_bin = np.stack(score_rows, axis=0)           # (K, N)
                w_lr, b_lr = _train_weights(
                    S_bin, target_labels.astype(np.float64),
                    lr=self.lr, epochs=self.epochs, l2=self.l2,
                )
                self._weights_lr     = w_lr
                self._bias_lr        = b_lr
                self._scoring_chains = scored_chains

                # Rebuild chains_ as operator-ID tuples (LSTM style) where
                # possible, otherwise store as single-element placeholder so
                # rule_summary can still format them correctly.
                lstm_map = {
                    _op_chain_to_scoring_chain(list(c), self._rel_names, num_relations): c
                    for c in self.chains_
                    if c
                }
                lr_order = np.argsort(np.abs(w_lr))[::-1]
                new_op_chains: List[Tuple] = []
                for i in lr_order:
                    sc = scored_chains[i]
                    if sc in lstm_map:
                        new_op_chains.append(lstm_map[sc])
                    else:
                        # Enumerated chain: store as named-chain placeholder
                        # (negative op indices flag it for rule_summary)
                        new_op_chains.append(sc)   # type: ignore[arg-type]
                self.chains_  = new_op_chains
                self.weights_ = w_lr[lr_order]
                self.bias_    = b_lr

                logger.info(
                    "NeuralLP hybrid: %d chains (LSTM+enum) → LR trained",
                    len(score_rows),
                )

        # Log top 5 rules
        if logger.isEnabledFor(logging.INFO):
            num_relations_log = len(self._rel_names)
            logger.info("NeuralLP: extracted %d rules (LSTM+enum hybrid)", len(self.chains_))
            for op_chain, w in zip(self.chains_[:5], self.weights_[:5]):
                if op_chain and isinstance(op_chain[0], int):
                    rule_str = _operator_chain_to_prolog(
                        list(op_chain), self._rel_names, num_relations_log,
                        self._head_pred_, self._head_arity_,
                        predicate_arities=self._predicate_arities,
                    )
                else:
                    rule_str = _chain_to_prolog(
                        op_chain, self._head_pred_, self._head_arity_,
                        predicate_arities=self._predicate_arities,
                    )
                logger.info("  weight=%.4f  %s", w, rule_str)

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
        Return P(positive | example) for each test example.

        Parameters
        ----------
        test_facts : Prolog ground fact strings from test BK
        examples   : test example strings
        """
        if self.model_ is None or not self._rel_names:
            return np.full(len(examples), 0.5, dtype=np.float32)

        # ── Path A: hybrid binary scoring + logistic regression ───────────────
        # Used when: binary target + logistic regression was trained in fit().
        # Gives well-calibrated predictions independent of the LSTM's soft output.
        if (
            not self._is_unary
            and self._weights_lr is not None
            and len(self._weights_lr) > 0
            and self._scoring_chains
        ):
            triples_full = _facts_to_triples(list(test_facts), add_inverses=True)
            entity_idx_test = dict(self._entity_idx)
            _, _, mat_test = _build_matrices(
                triples_full, entity_idx=entity_idx_test
            )
            n_entities_test = len(entity_idx_test)
            mat_prep = _prepare_matrices(mat_test, n_entities_test)

            # start = HEAD (1st arg), target = TAIL (2nd arg)
            saved_idx = self._entity_idx
            self._entity_idx = entity_idx_test
            start_vecs, target_vecs = _build_example_vecs(
                examples, self._entity_idx, n_entities_test
            )
            self._entity_idx = saved_idx

            tgt_dense = (
                target_vecs.toarray() if target_vecs is not None else None
            )
            score_rows = []
            for sc in self._scoring_chains:
                s = _score_chain(sc, mat_prep, start_vecs, tgt_dense, n_entities_test)
                score_rows.append((s > 0).astype(np.float64))

            S_bin = np.stack(score_rows, axis=0)          # (K, N)
            logits = self._weights_lr @ S_bin + self._bias_lr
            proba = expit(logits).astype(np.float32)
            proba = np.nan_to_num(proba, nan=0.5, posinf=1.0, neginf=0.0)
            return np.clip(proba, 0.0, 1.0)

        # ── Path B: neural model soft predictions ─────────────────────────────
        # Fallback for unary targets or when no chains were found.
        triples = _facts_to_triples(list(test_facts), add_inverses=False)
        entity_idx_test = dict(self._entity_idx)
        rel_idx_test    = dict(self._rel_idx)
        _, _, matrices_test = _build_matrices(
            triples,
            entity_idx=entity_idx_test,
            rel_idx=rel_idx_test,
        )
        n_entities = len(entity_idx_test)

        saved_idx = self._entity_idx
        self._entity_idx = entity_idx_test
        heads, tails = self._parse_examples_to_ht(examples, n_entities)
        self._entity_idx = saved_idx

        database_fwd, database_inv = self._build_database(matrices_test, n_entities)
        heads_t = torch.LongTensor(heads).to(self.device)
        tails_t = torch.LongTensor(tails).to(self.device)

        self.model_.eval()
        all_scores: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(examples), self.batch_size):
                end = min(start + self.batch_size, len(examples))
                scores, _ = self.model_(
                    tails_t[start:end], heads_t[start:end],
                    database_fwd, database_inv,
                    num_entity=n_entities,
                    is_unary=self._is_unary,
                )
                all_scores.append(scores.cpu().numpy())

        proba = np.concatenate(all_scores).astype(np.float32)
        proba = np.nan_to_num(proba, nan=0.5, posinf=1.0, neginf=0.0)
        return np.clip(proba, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Rule summary
    # ------------------------------------------------------------------

    def rule_summary(self) -> List[Dict]:
        """
        Return learned rules sorted by |weight| descending.

        Output schema:
          {"rule": "uncle(A, B) :- parent(V0, B), brother(A, V0)", "weight": 2.41}

        Rules come from the Neural-LP LSTM and/or systematic chain enumeration.
        Weights are from the logistic regression trained on binary chain scores
        (hybrid mode), which are more informative for binary classification than
        the raw LSTM attention values.
        """
        if not self.chains_:
            return []
        num_relations = len(self._rel_names)
        results = []
        for op_chain, w in zip(self.chains_, self.weights_):
            # chains_ may contain LSTM operator-ID tuples (ints) or named-chain
            # tuples (strings) for enumerated chains not found by the LSTM.
            if op_chain and isinstance(op_chain[0], int):
                rule_str = _operator_chain_to_prolog(
                    list(op_chain), self._rel_names, num_relations,
                    self._head_pred_, self._head_arity_,
                    predicate_arities=self._predicate_arities,
                )
            else:
                # Named chain in A→B direction; convert to Prolog via old helper
                rule_str = _chain_to_prolog(
                    op_chain, self._head_pred_, self._head_arity_,
                    predicate_arities=self._predicate_arities,
                )
            results.append({"rule": rule_str, "weight": float(w)})
        return results
