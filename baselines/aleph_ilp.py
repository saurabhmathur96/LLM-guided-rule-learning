"""
Traditional ILP baseline (Aleph-style sequential covering).

Implements the core of Aleph's PROGOL/FOIL algorithm in Python:

  1. Variable-ization: ground bottom-clause atoms are lifted to variable
     templates by replacing constants with named variables.  Constants shared
     with the head become head-variables (A, B, …); constants that appear in
     multiple body literals become linking variables (V0, V1, …); singleton
     constants are replaced by anonymous '_'.  This is the "theta-subsumption"
     step that Aleph performs when constructing the bottom clause.

  2. Sequential covering: learn one rule at a time until no positive examples
     remain uncovered or max_rules is reached.

  3. Beam search: starting from an empty body, greedily add the variable-ized
     literal that maximises the F1 compression score (equivalent to Aleph's
     default coverage heuristic).

  4. Prediction: Laplace-smoothed per-rule probability p(pos | covered by rule)
     = (tp + 1) / (tp + fp + 2).  Final score = max over covering rules;
     uncovered examples get the training prior.

Paper role: This is the "classical ILP" comparison showing:
  (a) GRAIL's gradient boosting framework outperforms sequential covering.
  (b) LLM-guided search is more efficient than exhaustive beam search.

References:
  Muggleton (1995) "Inverse Entailment and Progol." NGC 38:1255-1282.
  Srinivasan (2001) "The Aleph Manual." Tech Report, U. of Oxford.
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from grail.evaluator import RuleEvaluator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Atom / literal parsing
# ---------------------------------------------------------------------------

def _parse_atom(s: str) -> Tuple[str, List[str]]:
    """
    Parse a ground atom string into (functor, [arg, ...]).

    Handles atoms with and without arguments.
    E.g.  "parent(tom, ann)"  → ("parent", ["tom", "ann"])
          "male(tom)"         → ("male",   ["tom"])
    """
    s = s.strip().rstrip(".")
    m = re.match(r'^([a-zA-Z_]\w*)\((.+)\)$', s, re.DOTALL)
    if m:
        functor = m.group(1)
        # Split on top-level commas only (handles nested structures if any)
        args_str = m.group(2)
        args = [a.strip() for a in args_str.split(",")]
        return functor, args
    # No-argument atom
    return s, []


def _atom_to_str(functor: str, args: List[str]) -> str:
    if not args:
        return functor
    return f"{functor}({', '.join(args)})"


# ---------------------------------------------------------------------------
# Variable-ization
# ---------------------------------------------------------------------------

_VAR_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _variableize_bc(
    example: str,
    body_literals: List[str],
    min_link_count: int = 1,
) -> Tuple[str, List[str]]:
    """
    Convert a ground bottom clause to a variable-ized clause.

    Strategy:
      1. Parse the head to extract constants → assign head variables A, B, C, …
      2. Count how often each non-head constant appears across all body literals.
      3. Constants appearing >= min_link_count times become linking variables V0, V1, …
      4. Constants appearing < min_link_count times are replaced by '_' (anonymous).

    Returns:
      (var_head, [var_literal, ...])
    """
    head_functor, head_args = _parse_atom(example)

    # Assign head variable names
    head_var: Dict[str, str] = {}
    for i, a in enumerate(head_args):
        if i < len(_VAR_LETTERS):
            head_var[a] = _VAR_LETTERS[i]
        else:
            head_var[a] = f"H{i}"

    # Count occurrences of every non-head constant in body literals
    non_head_counts: Dict[str, int] = {}
    for lit in body_literals:
        _, args = _parse_atom(lit)
        for a in args:
            if a not in head_var and not _is_numeric(a):
                non_head_counts[a] = non_head_counts.get(a, 0) + 1

    # Assign linking variables to frequent non-head constants
    link_var: Dict[str, str] = {}
    v_idx = 0
    for const, cnt in sorted(non_head_counts.items(), key=lambda x: -x[1]):
        if cnt >= min_link_count:
            link_var[const] = f"V{v_idx}"
            v_idx += 1

    def _replace(arg: str) -> str:
        if arg in head_var:
            return head_var[arg]
        if arg in link_var:
            return link_var[arg]
        if _is_numeric(arg):
            return arg          # keep numeric constants as-is (e.g. bond types)
        return "_"

    var_head = _atom_to_str(head_functor, [_replace(a) for a in head_args])

    var_lits = []
    for lit in body_literals:
        f, args = _parse_atom(lit)
        var_args = [_replace(a) for a in args]
        var_lits.append(_atom_to_str(f, var_args))

    return var_head, var_lits


def _is_numeric(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Candidate literal extraction
# ---------------------------------------------------------------------------

def _extract_candidate_literals(
    pos_bcs: List[Dict],
    min_freq: int = 1,
) -> List[str]:
    """
    Build the set of distinct variable-ized literals from all positive BCs.

    Each BC is variable-ized w.r.t. its own head example, then all
    variable-ized body literals are pooled.  Literals containing only
    anonymous variables ('_') are discarded (they carry no relational info).

    Args:
        pos_bcs:  List of positive bottom clause dicts.
        min_freq: Minimum number of BCs a literal must appear in to be kept.
                  Increasing this prunes rare literals and speeds up beam search
                  at the cost of possibly missing uncommon but correct patterns.
                  Recommended: 1 (default) for small datasets, 2-3 for large.
    """
    counts: Dict[str, int] = {}
    for bc in pos_bcs:
        example = bc.get("example", bc.get("head", ""))
        body = bc.get("body", [])
        if not example or not body:
            continue
        try:
            _, var_lits = _variableize_bc(example, body)
        except Exception:
            continue
        bc_seen: set = set()
        for lit in var_lits:
            _, args = _parse_atom(lit)
            if args and all(a == "_" for a in args):
                continue
            if lit not in bc_seen:
                counts[lit] = counts.get(lit, 0) + 1
                bc_seen.add(lit)

    return sorted(lit for lit, cnt in counts.items() if cnt >= min_freq)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _f1_score(tp: int, fp: int, fn: int) -> float:
    """F1 compression score used for beam search."""
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom > 0 else 0.0


def _laplace_prob(tp: int, fp: int) -> float:
    """Laplace-smoothed positive probability for a rule."""
    return (tp + 1) / (tp + fp + 2)


# ---------------------------------------------------------------------------
# Coverage helper
# ---------------------------------------------------------------------------

def _get_coverage(
    rule_str: str,
    examples: List[str],
    evaluator: RuleEvaluator,
) -> np.ndarray:
    """
    Returns a boolean array indicating which examples the rule covers.
    Returns all-False on Prolog error (e.g. invalid rule syntax).
    """
    try:
        mask = evaluator.apply_rule(rule_str, examples)
        return mask.astype(bool)
    except Exception:
        return np.zeros(len(examples), dtype=bool)


# ---------------------------------------------------------------------------
# Beam search: learn one rule
# ---------------------------------------------------------------------------

def _beam_search_one_rule(
    head: str,
    pos_mask: np.ndarray,
    neg_mask: np.ndarray,
    candidate_literals: List[str],
    evaluator: RuleEvaluator,
    examples: List[str],
    beam_width: int,
    max_body_literals: int,
    min_pos_coverage: int,
) -> Optional[Dict]:
    """
    Beam search for the best rule body maximising F1 on residual positives.

    Literals must be variable-ized (contain variables, not ground constants).
    """
    n_pos = int(pos_mask.sum())
    if n_pos == 0:
        return None

    # Initial beam: empty body covers all examples
    init_mask = np.ones(len(examples), dtype=bool)
    beam: List[Tuple[List[str], np.ndarray]] = [([], init_mask)]

    best_rule: Optional[Dict] = None
    best_score = -np.inf

    for _depth in range(max_body_literals):
        candidates: List[Tuple[float, List[str], np.ndarray]] = []

        for body_lits, _current_mask in beam:
            already_used = set(body_lits)

            for lit in candidate_literals:
                if lit in already_used:
                    continue

                new_lits = body_lits + [lit]
                body_str = ", ".join(new_lits)
                rule_str = f"{head} :- {body_str}"

                new_mask = _get_coverage(rule_str, examples, evaluator)

                tp = int((new_mask & pos_mask).sum())
                fp = int((new_mask & neg_mask).sum())
                fn = n_pos - tp

                if tp < min_pos_coverage:
                    continue

                score = _f1_score(tp, fp, fn)
                candidates.append((score, new_lits, new_mask))

                if score > best_score:
                    best_score = score
                    best_rule = {
                        "rule": rule_str,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "score": score,
                    }

        if not candidates:
            break

        # Keep top-k beam entries
        candidates.sort(key=lambda x: x[0], reverse=True)
        beam = [(lits, mask) for _, lits, mask in candidates[:beam_width]]

    return best_rule


# ---------------------------------------------------------------------------
# AlephILP class
# ---------------------------------------------------------------------------

class AlephILP:
    """
    Sequential covering ILP learner (Aleph-style).

    Learns definite clauses with variable-ized bodies by iterating:
      1. Find best rule covering remaining positives (beam search).
      2. Remove the positives covered by that rule.
      3. Repeat until all positives covered or max_rules reached.

    Prediction: per-rule Laplace probabilities; uncovered examples
    receive the training prior.

    Args:
        max_rules:           Maximum number of rules to learn.
        beam_width:          Beam width for candidate search (Aleph default: 5).
        max_body_literals:   Maximum clause body length (Aleph clauselength).
        min_pos_coverage:    Minimum positives a rule must cover (Aleph minpos).
        min_link_count:      Minimum occurrence count for a constant to become
                             a linking variable (default: 1 = any shared constant).
    """

    def __init__(
        self,
        max_rules: int = 20,
        beam_width: int = 5,
        max_body_literals: int = 3,
        min_pos_coverage: int = 2,
        min_link_count: int = 1,
        min_freq: int = 1,
    ):
        self.max_rules = max_rules
        self.beam_width = beam_width
        self.max_body_literals = max_body_literals
        self.min_pos_coverage = min_pos_coverage
        self.min_link_count = min_link_count
        self.min_freq = min_freq

        self.rules: List[Dict] = []
        self.train_prior: float = 0.5

    def fit(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
        target_labels: np.ndarray,
        pos_bcs: List[Dict],
        eval_every: int = 1,
        test_evaluator: Optional[RuleEvaluator] = None,
        test_examples: Optional[List[str]] = None,
        y_test: Optional[np.ndarray] = None,
    ) -> List[Dict]:
        """
        Learn rules by sequential covering.

        Returns eval_history (list of metric dicts) if test data provided.
        """
        from grail.metrics import compute_metrics

        n_pos = int((target_labels == 1).sum())
        n_neg = int((target_labels == 0).sum())
        self.train_prior = (n_pos + 1) / (n_pos + n_neg + 2)

        pos_mask = target_labels == 1
        neg_mask = target_labels == 0

        # Build variable-ized hypothesis language from positive BCs
        candidate_literals = _extract_candidate_literals(pos_bcs, min_freq=self.min_freq)
        logger.info(
            f"AlephILP: {n_pos} pos / {n_neg} neg | "
            f"{len(candidate_literals)} variable-ized candidates "
            f"(min_freq={self.min_freq}) | "
            f"beam_width={self.beam_width} | max_body={self.max_body_literals}"
        )

        head = _infer_head(examples, target_labels)
        logger.info(f"Rule head template: {head}")

        remaining_pos = pos_mask.copy()
        eval_history: List[Dict] = []

        for rule_idx in range(self.max_rules):
            if remaining_pos.sum() == 0:
                logger.info("All positives covered — stopping.")
                break

            logger.info(
                f"  Rule {rule_idx + 1}: {int(remaining_pos.sum())} positives remaining"
            )

            result = _beam_search_one_rule(
                head=head,
                pos_mask=remaining_pos,
                neg_mask=neg_mask,
                candidate_literals=candidate_literals,
                evaluator=evaluator,
                examples=examples,
                beam_width=self.beam_width,
                max_body_literals=self.max_body_literals,
                min_pos_coverage=self.min_pos_coverage,
            )

            if result is None:
                logger.info("  No improving rule found — stopping.")
                break

            result["prob"] = _laplace_prob(result["tp"], result["fp"])
            self.rules.append(result)

            logger.info(
                f"  Learned: {result['rule']}  "
                f"(tp={result['tp']}, fp={result['fp']}, "
                f"score={result['score']:.4f}, prob={result['prob']:.3f})"
            )

            # Remove covered positives
            rule_mask = _get_coverage(result["rule"], examples, evaluator)
            remaining_pos = remaining_pos & ~rule_mask

            # Optional per-rule test evaluation
            if (
                test_evaluator is not None
                and test_examples is not None
                and y_test is not None
                and len(self.rules) % eval_every == 0
            ):
                proba = self.predict_proba(test_evaluator, test_examples)
                m = compute_metrics(y_test, proba)
                m["iteration"] = len(self.rules)
                eval_history.append(m)
                logger.info(
                    f"  → AUC-ROC={m['auc_roc']:.4f} | "
                    f"AUC-PR={m['auc_pr']:.4f} | "
                    f"LogLoss={m['log_loss']:.4f}"
                )

        logger.info(f"AlephILP: learned {len(self.rules)} rules.")
        return eval_history

    def predict_proba(
        self,
        evaluator: RuleEvaluator,
        examples: List[str],
    ) -> np.ndarray:
        """
        Per-example positive probability.
        Covered examples: max(rule.prob) over covering rules.
        Uncovered examples: training prior.
        """
        proba = np.full(len(examples), self.train_prior)
        for rule in self.rules:
            mask = _get_coverage(rule["rule"], examples, evaluator)
            proba[mask] = np.maximum(proba[mask], rule["prob"])
        return proba

    def rule_summary(self) -> List[Dict]:
        return [
            {
                "rule": r["rule"],
                "tp": r["tp"],
                "fp": r["fp"],
                "score": r["score"],
                "prob": r["prob"],
            }
            for r in self.rules
        ]


# ---------------------------------------------------------------------------
# Head inference
# ---------------------------------------------------------------------------

def _infer_head(examples: List[str], labels: np.ndarray) -> str:
    """
    Infer variable-ized head template from the first positive example.

    e.g. "active(d1)"     → "active(A)"
         "uncle(tom, henry)" → "uncle(A,B)"
    """
    pos_examples = [e for e, l in zip(examples, labels) if l == 1]
    if not pos_examples:
        raise ValueError("No positive examples to infer rule head from.")

    first = pos_examples[0].strip().rstrip(".")
    if "(" not in first:
        return first

    functor = first[:first.index("(")]
    arity = first.count(",") + 1
    args = ",".join(_VAR_LETTERS[i] if i < len(_VAR_LETTERS) else f"H{i}"
                    for i in range(arity))
    return f"{functor}({args})"
