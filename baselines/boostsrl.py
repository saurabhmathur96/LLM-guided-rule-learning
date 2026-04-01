"""
BoostSRL baselines.

Two implementations of the Natarajan et al. (2012) algorithm:

BoostSRL (depth-1 stumps)
--------------------------
Functional gradient boosting where the weak learner at each step is found by
beam search over variable-ized body literals scored by residual MSE — same
gradient framework as GRAIL but replacing the LLM with exhaustive search.
The weak learner is a depth-1 decision stump (one conjunctive rule, two leaves).

BoostedRRT (full Relational Regression Trees)
---------------------------------------------
The actual BoostSRL algorithm from Natarajan et al. (2012): each weak learner
is a full binary Relational Regression Tree (RRT) grown by recursive
partitioning.  Each internal node tests one additional conjunctive literal,
splitting examples into "satisfied" (left) and "not satisfied" (right)
sub-populations that are then recursed independently with depth ≤ max_tree_depth.

A depth-d tree has up to 2^d leaves, each with its own regression weight.
This is strictly more expressive than a depth-1 stump: the right branch
(examples not satisfying the current path) gets its own specialisation
rather than a single shared default weight.

  BoostSRL stump (depth 1):                  BoostedRRT (depth 2):
    if L1: w1  else: w0                         if L1:
                                                  if L2: w11  else: w10
                                                else:
                                                  if L3: w01  else: w00

Algorithm per BoostedRRT step
------------------------------
1. Compute pseudo-residuals r_i = y_i − σ(F_{t-1}(x_i)).
2. Sample positive bottom clauses (residual-weighted, same as GRAIL).
3. Extract variable-ized candidate literals from sampled BCs.
4. Grow an RRT:
   a. At each node, find the literal whose addition minimises the
      weighted MSE of the two-partition split on active examples.
   b. Split active examples into covered (left) and uncovered (right).
   c. Recurse on each partition with depth + 1; the right child uses the
      SAME accumulated body as the parent (failed literal not included),
      so it can find a completely independent rule path.
   d. Leaves store mean(r_i) over examples reaching that leaf.
5. Add tree to ensemble: F_t = F_{t-1} + η · RRT_t(x).

Comparison to paper baselines
------------------------------
  GRAIL:      LLM proposes candidates → gradient selects best (stump).
  BoostSRL:   MSE beam search → stump weak learner.
  BoostedRRT: MSE recursive splitting → full RRT weak learner (Natarajan 2012).
  AlephILP:   F1-guided beam search, sequential covering (no boosting).

References
----------
Natarajan et al. (2012) "Gradient-based Boosting for Statistical Relational
Learning: The Relational Dependency Network Case." Machine Learning 86(1).

Khot et al. (2011) "Learning Markov Logic Networks via Functional Gradient
Boosting." ICDM 2011.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import expit, softmax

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


# =============================================================================
# BoostedRRT — Functional Gradient Boosting with Relational Regression Trees
# =============================================================================

@dataclass
class _RRTNode:
    """
    Node in a Relational Regression Tree.

    Leaf nodes store the mean residual of examples routed there.
    Internal nodes test whether `split_body` (a conjunctive Prolog query)
    is satisfied, routing examples left (satisfied) or right (not satisfied).

    The `split_body` on the True (left) path is the parent's accumulated body
    PLUS the new split literal.  The right child inherits the parent's body
    WITHOUT the split literal, so the right subtree can find a completely
    independent rule path for examples that failed the split.
    """
    is_leaf: bool
    leaf_value: float = 0.0
    # ---- internal node fields ----
    split_body: List[str] = field(default_factory=list)   # body_so_far + split_literal
    left:  Optional["_RRTNode"] = None   # split_body satisfied
    right: Optional["_RRTNode"] = None   # split_body NOT satisfied


def _grow_rrt(
    head: str,
    examples: List[str],
    residuals: np.ndarray,
    evaluator,
    candidate_literals: List[str],
    body_so_far: List[str],
    active_indices: np.ndarray,
    depth: int,
    max_depth: int,
    min_leaf: int,
) -> _RRTNode:
    """
    Recursively grow a Relational Regression Tree.

    At each node we find the literal whose addition to `body_so_far` produces
    the greatest MSE reduction on the residuals of `active_indices`.  We then
    split and recurse:

      Left  child: body_so_far + [best_literal]   (examples where split holds)
      Right child: body_so_far                     (examples where split fails)

    The right child body does NOT include the failed literal, so its future
    splits are completely independent — this is what lets the tree represent
    disjunctive patterns.
    """
    n = len(active_indices)
    leaf_val = float(residuals[active_indices].mean()) if n > 0 else 0.0

    if depth >= max_depth or n < min_leaf:
        return _RRTNode(is_leaf=True, leaf_value=leaf_val)

    active_examples = [examples[i] for i in active_indices]
    active_residuals = residuals[active_indices]

    best_lit: Optional[str] = None
    best_mse = float("inf")
    best_left_local: Optional[np.ndarray] = None
    best_right_local: Optional[np.ndarray] = None

    used = set(body_so_far)
    for lit in candidate_literals:
        if lit in used:
            continue

        rule_str = f"{head} :- {', '.join(body_so_far + [lit])}"
        try:
            local_mask = evaluator.apply_rule(rule_str, active_examples)
        except Exception:
            continue

        l_idx = np.where(local_mask == 1)[0]
        r_idx = np.where(local_mask == 0)[0]
        if len(l_idx) == 0 or len(r_idx) == 0:
            continue

        r_l, r_r = active_residuals[l_idx], active_residuals[r_idx]
        # Weighted within-partition variance (MSE reduction criterion)
        mse = (
            np.sum((r_l - r_l.mean()) ** 2) + np.sum((r_r - r_r.mean()) ** 2)
        ) / n

        if mse < best_mse:
            best_mse = mse
            best_lit = lit
            best_left_local  = l_idx
            best_right_local = r_idx

    if best_lit is None:
        return _RRTNode(is_leaf=True, leaf_value=leaf_val)

    split_body = body_so_far + [best_lit]

    left = _grow_rrt(
        head, examples, residuals, evaluator, candidate_literals,
        split_body,           # True path accumulates the new literal
        active_indices[best_left_local],
        depth + 1, max_depth, min_leaf,
    )
    right = _grow_rrt(
        head, examples, residuals, evaluator, candidate_literals,
        body_so_far,          # False path keeps parent body unchanged
        active_indices[best_right_local],
        depth + 1, max_depth, min_leaf,
    )
    return _RRTNode(is_leaf=False, leaf_value=leaf_val,
                    split_body=split_body, left=left, right=right)


def _apply_rrt(
    tree: _RRTNode,
    head: str,
    evaluator,
    examples: List[str],
) -> np.ndarray:
    """
    Route each example through the tree and return its leaf value.

    Each internal node evaluates `head :- split_body` on the active subset;
    satisfied examples go left, unsatisfied go right.
    """
    result = np.zeros(len(examples), dtype=float)

    def _recurse(node: _RRTNode, active_idx: np.ndarray) -> None:
        if len(active_idx) == 0:
            return
        if node.is_leaf:
            result[active_idx] = node.leaf_value
            return
        rule_str = f"{head} :- {', '.join(node.split_body)}"
        try:
            local_mask = evaluator.apply_rule(rule_str,
                                              [examples[i] for i in active_idx])
        except Exception:
            result[active_idx] = node.leaf_value
            return
        _recurse(node.left,  active_idx[local_mask == 1])
        _recurse(node.right, active_idx[local_mask == 0])

    _recurse(tree, np.arange(len(examples)))
    return result


def _rrt_to_dict(node: _RRTNode) -> dict:
    """Serialise an RRT to a JSON-compatible dict."""
    d: dict = {"is_leaf": node.is_leaf, "leaf_value": node.leaf_value,
               "split_body": node.split_body}
    if not node.is_leaf:
        d["left"]  = _rrt_to_dict(node.left)
        d["right"] = _rrt_to_dict(node.right)
    return d


def _rrt_from_dict(d: dict) -> _RRTNode:
    """Deserialise an RRT from a JSON-compatible dict."""
    node = _RRTNode(is_leaf=d["is_leaf"], leaf_value=d["leaf_value"],
                    split_body=d["split_body"])
    if not node.is_leaf:
        node.left  = _rrt_from_dict(d["left"])
        node.right = _rrt_from_dict(d["right"])
    return node


def _rrt_leaf_rules(node: _RRTNode, head: str) -> List[Dict]:
    """
    Extract leaf-level rules and weights from a tree (for logging/export).

    Each leaf's rule body is reconstructed from the path taken from the root:
      - Going left at an internal node adds that node's split literal to the path.
      - Going right does NOT add the split literal (the right branch represents
        examples that failed the test, and may find a different path).

    Since `split_body` on internal nodes = parent_body_so_far + split_literal,
    the right-branch path is `split_body[:-1]` (drop the last literal).
    """
    rules: List[Dict] = []

    def _walk(n: _RRTNode, path: List[str]) -> None:
        if n.is_leaf:
            if path:
                rules.append({"rule": f"{head} :- {', '.join(path)}",
                               "leaf_value": n.leaf_value})
            else:
                # Root-level leaf (no conditions satisfied at all) — include as default
                rules.append({"rule": f"{head} :- true",
                               "leaf_value": n.leaf_value})
            return
        # Left child: split was satisfied — full split_body is the path
        _walk(n.left,  n.split_body)
        # Right child: split failed — path excludes the failed literal
        _walk(n.right, n.split_body[:-1])

    _walk(node, [])
    return rules


# ---------------------------------------------------------------------------
# Tree visualisation
# ---------------------------------------------------------------------------

def _rrt_to_text(node: _RRTNode, indent: int = 0) -> List[str]:
    """
    Render an RRT as an indented ASCII text tree.

    Example output:
        [SPLIT] brother(A, V0)
        ├── TRUE:
        │       [SPLIT] parent(V0, B)
        │       ├── TRUE:
        │       │       [LEAF] value = +0.4321
        │       └── FALSE:
        │               [LEAF] value = -0.1234
        └── FALSE:
                [LEAF] value = -0.0987
    """
    prefix = "        " * indent
    lines: List[str] = []

    if node.is_leaf:
        lines.append(f"{prefix}[LEAF] value = {node.leaf_value:+.4f}")
        return lines

    condition = ", ".join(node.split_body)
    lines.append(f"{prefix}[SPLIT] {condition}")

    lines.append(f"{prefix}├── TRUE:")
    lines.extend(_rrt_to_text(node.left,  indent + 1))

    lines.append(f"{prefix}└── FALSE:")
    lines.extend(_rrt_to_text(node.right, indent + 1))

    return lines


def _rrt_to_dot(node: _RRTNode, head: str) -> str:
    """
    Render an RRT as a Graphviz DOT string.

    Usage:
        dot_str = _rrt_to_dot(tree, head)
        # Save to file and render:
        #   echo "$dot_str" | dot -Tpng -o tree.png
    """
    lines: List[str] = [
        "digraph RRT {",
        '  node [shape=box fontname="Courier" style=filled];',
        f'  label="{head}";',
    ]
    counter = [0]

    def _walk(n: _RRTNode, parent_id: Optional[int], edge_label: str) -> None:
        nid = counter[0]
        counter[0] += 1

        if n.is_leaf:
            label = f"LEAF\\nvalue = {n.leaf_value:+.4f}"
            lines.append(
                f'  n{nid} [label="{label}" shape=ellipse fillcolor=lightyellow];'
            )
        else:
            condition = "\\n".join(n.split_body)
            label = f"SPLIT\\n{condition}"
            lines.append(f'  n{nid} [label="{label}" fillcolor=lightblue];')

        if parent_id is not None:
            colour = "darkgreen" if edge_label == "TRUE" else "crimson"
            lines.append(
                f'  n{parent_id} -> n{nid} [label="{edge_label}" '
                f'color={colour} fontcolor={colour}];'
            )

        if not n.is_leaf:
            _walk(n.left,  nid, "TRUE")
            _walk(n.right, nid, "FALSE")

    _walk(node, None, "")
    lines.append("}")
    return "\n".join(lines)


_rrt_logger = logging.getLogger(__name__)


class BoostedRRT:
    """
    Functional gradient boosting with Relational Regression Trees (RRTs).

    This is the full RDN-Boost algorithm from Natarajan et al. (2012).
    Each boosting step grows one RRT of depth ≤ max_tree_depth:

      F_T(x) = F_0 + η · Σ_{t=1}^{T} RRT_t(x)
      P(y=1|x) = σ(F_T(x))

    RRT growth at step t:
      1. Compute residuals r_i = y_i − σ(F_{t-1}(x_i)).
      2. Sample positive BCs (residual-weighted, same as GRAIL).
      3. Extract variable-ized candidate literals.
      4. Grow RRT by recursive MSE-minimising literal selection.
      5. Leaf values = mean(r_i) over examples reaching each leaf.

    Key difference from BoostSRL (depth-1 stump):
      A depth-d tree partitions the training set into up to 2^d groups,
      each with its own regression weight.  The right branch at any node
      does NOT include the failed literal — it represents a disjunctive
      alternative path, allowing e.g.:
        if acted_in(A,M) ∧ directed(B,M): w11   ← direct collaboration
        if acted_in(A,M) ∧ genre(M,G):    w10   ← genre affinity
        else:                              w00   ← no evidence

    Args:
        config:         ExperimentConfig (learning rate, sample_size, seed).
        max_tree_depth: Maximum depth of each RRT (default: 3).
        min_leaf:       Minimum examples at a node to allow further splitting
                        (default: 2 — prevents single-example leaves).
    """

    def __init__(
        self,
        config,
        max_tree_depth: int = 3,
        min_leaf: int = 2,
    ):
        self.config = config
        self.max_tree_depth = max_tree_depth
        self.min_leaf = min_leaf
        self.F0: float = 0.0
        self._trees: List[Tuple[_RRTNode, str]] = []   # (tree, head_template)
        self._rng = np.random.default_rng(config.seed)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def fit_init(self, target_labels: np.ndarray) -> None:
        """Set F_0 = log(n+/n-) (log-odds prior)."""
        n_pos = int(target_labels.sum())
        n_neg = len(target_labels) - n_pos
        if n_pos > 0 and n_neg > 0:
            self.F0 = float(np.log(n_pos / n_neg))
        else:
            _rrt_logger.warning("Cannot compute log-odds; using F_0 = 0.")
            self.F0 = 0.0
        _rrt_logger.info(f"BoostedRRT F_0 = {self.F0:.4f}")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_scores(self, evaluator, examples: List[str]) -> np.ndarray:
        """Raw additive log-odds F_T(x) for each example."""
        F = np.full(len(examples), self.F0, dtype=float)
        lr = self.config.boosting.learning_rate
        for tree, head in self._trees:
            F += lr * _apply_rrt(tree, head, evaluator, examples)
        return F

    def predict_proba(self, evaluator, examples: List[str]) -> np.ndarray:
        """Probability estimates P(y=1|x) = σ(F_T(x))."""
        return expit(self.predict_scores(evaluator, examples))

    # ------------------------------------------------------------------
    # Boosting step
    # ------------------------------------------------------------------

    def step(
        self,
        evaluator,
        examples: List[str],
        bc: List[Dict],
        target_labels: np.ndarray,
        **kwargs,
    ) -> Optional[_RRTNode]:
        """
        One gradient boosting iteration: grow one RRT and add to ensemble.

        Returns the grown tree, or None if no informative split was found.
        """
        cfg = self.config.boosting

        # --- Compute residuals ---
        F = self.predict_scores(evaluator, examples)
        p = expit(F)
        residuals = target_labels - p

        _rrt_logger.info(
            f"BoostedRRT step {len(self._trees) + 1}: "
            f"mean |r| = {np.abs(residuals).mean():.4f}"
        )

        # --- Sample bottom clauses (residual-weighted, same as GRAIL) ---
        n = cfg.sample_size // 2
        pos_idx = np.where(target_labels == 1)[0]
        neg_idx = np.where(target_labels == 0)[0]
        pos_p = softmax(residuals[pos_idx])
        neg_p = softmax(-residuals[neg_idx])
        sp = self._rng.choice(pos_idx, size=min(n, len(pos_idx)),
                               replace=False, p=pos_p)
        sn = self._rng.choice(neg_idx, size=min(n, len(neg_idx)),
                               replace=False, p=neg_p)
        pos_bcs = [bc[i] for i in sp]
        all_bcs = [bc[i] for i in np.concatenate([sp, sn])]

        # --- Extract variable-ized candidate literals ---
        candidate_literals = _extract_candidate_literals(all_bcs)
        if not candidate_literals:
            _rrt_logger.warning("BoostedRRT: no candidate literals in sampled BCs")
            return None

        # --- Infer head template from positive examples ---
        pos_strs = [b.get("example", b.get("head", "")) for b in pos_bcs]
        try:
            head = _infer_head(pos_strs, np.ones(len(pos_strs)))
        except Exception:
            _rrt_logger.debug("BoostedRRT: could not infer head template")
            return None

        # --- Grow the RRT ---
        tree = _grow_rrt(
            head=head,
            examples=examples,
            residuals=residuals,
            evaluator=evaluator,
            candidate_literals=candidate_literals,
            body_so_far=[],
            active_indices=np.arange(len(examples)),
            depth=0,
            max_depth=self.max_tree_depth,
            min_leaf=self.min_leaf,
        )

        # --- Sanity check: tree must assign more than one distinct value ---
        pred = _apply_rrt(tree, head, evaluator, examples)
        if np.unique(np.round(pred, 8)).size <= 1:
            _rrt_logger.debug("BoostedRRT: trivial tree (single leaf) — skipping")
            return None

        self._trees.append((tree, head))

        leaf_rules = _rrt_leaf_rules(tree, head)
        for r in leaf_rules[:5]:
            _rrt_logger.debug(f"  leaf: {r['rule']} → {r['leaf_value']:.4f}")
        _rrt_logger.info(
            f"  → RRT added: {len(leaf_rules)} leaves, "
            f"depth ≤ {self.max_tree_depth}"
        )
        return tree

    # ------------------------------------------------------------------
    # Summary / persistence
    # ------------------------------------------------------------------

    def rule_summary(self) -> List[Dict]:
        """Flatten all tree leaves into a list of rule dicts for export."""
        summary: List[Dict] = []
        for t_idx, (tree, head) in enumerate(self._trees):
            for r in _rrt_leaf_rules(tree, head):
                summary.append({
                    "tree": t_idx + 1,
                    "rule": r["rule"],
                    "leaf_value": r["leaf_value"],
                })
        return summary

    def visualize_tree(self, tree_idx: int = 0, fmt: str = "text") -> str:
        """
        Return a text representation of one boosting tree.

        Args:
            tree_idx: 0-based index of the tree to visualise.
            fmt:      "text" for indented ASCII art (default),
                      "dot"  for Graphviz DOT source (render with
                             ``dot -Tpng -o tree.png``).

        Example — ASCII::

            tree_0 = model.visualize_tree(0)
            print(tree_0)

            Tree 1 — head: uncle(A, B)
            [SPLIT] brother(A, V0)
            ├── TRUE:
                    [SPLIT] parent(V0, B)
                    ├── TRUE:
                            [LEAF] value = +0.4500
                    └── FALSE:
                            [LEAF] value = -0.1200
            └── FALSE:
                    [LEAF] value = -0.0900

        Example — Graphviz DOT::

            dot_src = model.visualize_tree(0, fmt="dot")
            with open("tree_0.dot", "w") as f:
                f.write(dot_src)
            # Then: dot -Tpng tree_0.dot -o tree_0.png
        """
        if not self._trees:
            return "<BoostedRRT: no trees grown yet>"
        if tree_idx >= len(self._trees):
            raise IndexError(
                f"tree_idx {tree_idx} out of range (model has {len(self._trees)} trees)"
            )

        tree, head = self._trees[tree_idx]

        if fmt == "dot":
            return _rrt_to_dot(tree, head)

        # ASCII text
        header = f"Tree {tree_idx + 1} / {len(self._trees)}  —  head: {head}"
        lines = [header, "=" * len(header)]
        lines.extend(_rrt_to_text(tree, indent=0))
        return "\n".join(lines)

    def save(self, path: Path) -> None:
        """Serialise model to JSON."""
        state = {
            "F0": self.F0,
            "learning_rate": self.config.boosting.learning_rate,
            "trees": [{"tree": _rrt_to_dict(t), "head": h}
                      for t, h in self._trees],
        }
        Path(path).write_text(json.dumps(state, indent=2))
        _rrt_logger.debug(f"BoostedRRT saved → {path} ({len(self._trees)} trees)")

    def load(self, path: Path) -> None:
        """Deserialise model from JSON."""
        state = json.loads(Path(path).read_text())
        self.F0 = float(state.get("F0", 0.0))
        self._trees = [
            (_rrt_from_dict(entry["tree"]), entry["head"])
            for entry in state.get("trees", [])
        ]
        _rrt_logger.info(
            f"BoostedRRT loaded from {path}: "
            f"F0={self.F0:.4f}, {len(self._trees)} trees"
        )
