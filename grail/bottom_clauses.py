"""
Aleph-free bottom clause generation for GRAIL.

Instead of Aleph's saturation procedure, we collect relevant context for
each example via a two-phase BFS over background knowledge:

  Phase 1 — Ground-fact BFS (no Prolog needed):
    Starting from the constants in the example, scan all ground BK facts
    for any that mention a frontier constant.  Collect those facts; their
    new constants form the next frontier.  Repeat for max_depth rounds.

  Phase 2 — Derived-predicate grounding (Prolog required):
    For predicates defined by rules in BK (e.g. sibling/2, brother/2),
    query the Prolog instance for all provable ground atoms involving
    each frontier constant.  This makes derived facts available to the
    LLM without requiring Aleph.

The output format is identical to gen_bc.py's original output:
    [{"example": str, "head": str, "body": [str, ...]}, ...]

The head is the example itself (ground), not a variabilised clause.
The body is a list of ground Prolog facts.  The LLM receives this
as structured context and is expected to abstract the pattern into
a first-order rule using variables.

Advantages over Aleph saturation:
  - No dependency on the Aleph SWI-Prolog pack
  - Works on any SWI-Prolog + PySwip installation
  - Ground facts are more readable for LLMs than variabilised clauses
  - Easily tunable via max_depth
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Set, Tuple
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

from pyswip import Prolog

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BK parsing helpers
# ---------------------------------------------------------------------------

def _parse_bk(bk_text: str) -> Tuple[List[str], List[str]]:
    """
    Split raw BK text into ground facts and Prolog rules.

    Lines starting with '%' are comments and are skipped.
    Lines containing ':-' (after stripping) are rules; everything else is a fact.
    """
    ground_facts: List[str] = []
    rules: List[str] = []
    for line in bk_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        code = re.sub(r"%.*$", "", stripped).strip().rstrip(".")
        if not code:
            continue
        # Aleph directives (modeh, modeb, determination, :- use_module, etc.)
        # are not needed for our approach — skip them silently.
        if code.startswith(":- "):
            continue
        if ":-" in code:
            rules.append(code)
        else:
            ground_facts.append(code)
    return ground_facts, rules


def _load_prolog(ground_facts: List[str], rules: List[str]) -> Prolog:
    """Load facts and rules into a fresh Prolog instance."""
    prolog = Prolog()
    for item in ground_facts + rules:
        try:
            prolog.assertz(item)
        except Exception as exc:
            logger.debug(f"assertz failed ({item!r}): {exc}")
    return prolog


def _parse_pred_arity(clause: str) -> Optional[Tuple[str, int]]:
    """
    Extract (predicate_name, arity) from a fact or rule-head string.
    Returns None for directives or malformed clauses.
    """
    head = clause.split(":-")[0].strip()
    m = re.match(r"(\w+)\((.*)\)$", head, re.DOTALL)
    if not m:
        return None
    pred = m.group(1)
    args_str = m.group(2).strip()
    if not args_str:
        return pred, 0
    # Count top-level commas to determine arity
    depth, arity = 0, 1
    for ch in args_str:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        elif ch == "," and depth == 0:
            arity += 1
    return pred, arity


def _extract_known_predicates(
    ground_facts: List[str],
    rules: List[str],
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Categorise predicates into:
      ground_preds  — appear only as ground facts (no rule defines them)
      rule_preds    — have at least one defining rule in BK

    Returns (ground_preds, rule_preds), each a dict {name: arity}.
    """
    fact_preds: Dict[str, int] = {}
    rule_head_preds: Dict[str, int] = {}

    for f in ground_facts:
        result = _parse_pred_arity(f)
        if result:
            fact_preds[result[0]] = result[1]

    for r in rules:
        result = _parse_pred_arity(r)
        if result:
            rule_head_preds[result[0]] = result[1]

    ground_preds = {k: v for k, v in fact_preds.items() if k not in rule_head_preds}
    return ground_preds, rule_head_preds


# ---------------------------------------------------------------------------
# Constant extraction
# ---------------------------------------------------------------------------

def _constants_in(text: str) -> Set[str]:
    """
    Extract Prolog atom constants (lowercase identifiers) from a string.
    Skips the first token before '(' (the predicate name) to avoid
    including predicate names as entity constants.
    Skips numeric literals.
    """
    paren = text.find("(")
    if paren == -1:
        return set()
    args_part = text[paren:]
    return set(re.findall(r"\b([a-z][a-zA-Z0-9_]*)\b", args_part))


# ---------------------------------------------------------------------------
# Prolog-based derived fact grounding
# ---------------------------------------------------------------------------

def _ground_derived_facts(
    prolog: Prolog,
    const: str,
    pred_name: str,
    arity: int,
) -> List[str]:
    """
    Query Prolog for all provable ground facts of pred_name/arity
    that have `const` in at least one argument position.
    """
    found: Set[str] = set()
    for pos in range(arity):
        # Build query: pred(A0, A1, ..., const, ..., An)
        arg_vars = [f"A{j}" if j != pos else const for j in range(arity)]
        query = f"{pred_name}({', '.join(arg_vars)})"
        free_vars = [f"A{j}" for j in range(arity) if j != pos]
        try:
            for sol in prolog.query(query):
                ground_args: List[str] = []
                for j in range(arity):
                    if j == pos:
                        ground_args.append(const)
                    else:
                        val = sol.get(f"A{j}")
                        if val is None:
                            break
                        ground_args.append(
                            val.decode() if isinstance(val, bytes) else str(val)
                        )
                else:
                    found.add(f"{pred_name}({', '.join(ground_args)})")
        except Exception:
            pass
    return list(found)


# ---------------------------------------------------------------------------
# Main BFS body builder
# ---------------------------------------------------------------------------

def _build_body(
    initial_constants: Set[str],
    ground_facts: List[str],
    prolog: Prolog,
    rule_preds: Dict[str, int],
    max_depth: int,
    high_freq_consts: Optional[Set[str]] = None,
) -> List[str]:
    """
    Collect relevant ground facts for an example via two-phase BFS.

    Phase 1: inverted-index lookup of ground_facts for frontier constants.
    Phase 2: Prolog queries for derived (rule-defined) predicates only.

    Args:
        high_freq_consts: Set of "type constants" (e.g. element symbols like
            'c', 'h', 'n') that appear in many facts.  These are included
            in body facts that match, but are NOT added to the BFS frontier,
            preventing the frontier from exploding to include all compounds.
    """
    if high_freq_consts is None:
        high_freq_consts = set()

    # Build an inverted index: constant -> set of fact indices.
    # Indexed over ALL constants in each fact (including high-freq ones) so
    # that facts are still found when a frontier constant co-occurs with a
    # high-freq constant.
    const_to_fact_indices: Dict[str, Set[int]] = {}
    fact_constants: List[Set[str]] = []
    for idx, fact in enumerate(ground_facts):
        consts = _constants_in(fact)
        fact_constants.append(consts)
        for c in consts:
            if c not in const_to_fact_indices:
                const_to_fact_indices[c] = set()
            const_to_fact_indices[c].add(idx)

    seen_consts = set(initial_constants)
    frontier = set(initial_constants)
    body: List[str] = []
    # Phase 1 deduplication uses integer indices into ground_facts.
    seen_fact_indices: Set[int] = set()
    # Phase 2 deduplication uses the fact string (derived facts have no index).
    seen_derived_facts: Set[str] = set()

    for _ in range(max_depth):
        if not frontier:
            break
        next_frontier: Set[str] = set()

        # Phase 1: inverted-index lookup — only visit facts that mention at
        # least one frontier constant, reducing O(n*m) to O(hits).
        candidate_indices: Set[int] = set()
        for c in frontier:
            candidate_indices.update(const_to_fact_indices.get(c, set()))

        for idx in candidate_indices:
            if idx in seen_fact_indices:
                continue
            fact = ground_facts[idx]
            seen_fact_indices.add(idx)
            body.append(fact)
            # Do NOT expand from high-frequency type constants
            consts = fact_constants[idx]
            new = consts - seen_consts - high_freq_consts
            next_frontier.update(new)
            seen_consts.update(consts)

        # Phase 2: derived predicates via Prolog queries
        for const in frontier:
            for pred_name, arity in rule_preds.items():
                for fact in _ground_derived_facts(prolog, const, pred_name, arity):
                    if fact in seen_derived_facts:
                        continue
                    seen_derived_facts.add(fact)
                    body.append(fact)
                    new = _constants_in(fact) - seen_consts - high_freq_consts
                    next_frontier.update(new)
                    seen_consts.update(_constants_in(fact))

        frontier = next_frontier

    return body


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _compute_high_freq_consts(
    ground_facts: List[str],
    threshold_frac: float = 0.05,
) -> Set[str]:
    """
    Identify "type constants" — constants that appear in more than
    threshold_frac of all ground facts.  These are shared categorical
    values (e.g. element symbols 'c', 'h', 'n', bond type integers)
    that appear in many facts from different entities and should not
    be used as BFS expansion points.

    Args:
        threshold_frac: fraction of total facts; constants appearing
            in > threshold_frac * N facts are classified as type
            constants (default: 5%).
    """
    from collections import Counter
    cnt: Counter = Counter()
    for fact in ground_facts:
        for c in _constants_in(fact):
            cnt[c] += 1
    threshold = max(2, int(len(ground_facts) * threshold_frac))
    return {c for c, n in cnt.items() if n > threshold}


def _build_for_examples(
    examples: List[str],
    ground_facts: List[str],
    rules: List[str],
    max_depth: int,
    high_freq_threshold: float,
) -> List[Dict]:
    _, rule_preds = _extract_known_predicates(ground_facts, rules)
    high_freq = _compute_high_freq_consts(ground_facts, high_freq_threshold)
    if high_freq:
        logger.debug(
            f"High-freq type constants (excluded from BFS frontier): "
            f"{sorted(high_freq)[:20]}"
        )

    prolog = _load_prolog(ground_facts, rules)

    results: List[Dict] = []
    for i, example in enumerate(examples):
        constants = _constants_in(example)
        body = _build_body(constants, ground_facts, prolog, rule_preds, max_depth, high_freq)
        results.append({"example": example, "head": example, "body": body})
        logger.debug(f"  [{i+1}/{len(examples)}] {example} → {len(body)} body literals")
    return results


def _chunk_indices(n: int, k: int) -> List[Tuple[int, int]]:
    k = max(1, min(k, n))
    chunk = (n + k - 1) // k
    return [(i, min(i + chunk, n)) for i in range(0, n, chunk)]


def _worker_build(
    examples: List[str],
    ground_facts: List[str],
    rules: List[str],
    max_depth: int,
    high_freq_threshold: float,
) -> List[Dict]:
    return _build_for_examples(examples, ground_facts, rules, max_depth, high_freq_threshold)


def get_bottom_clauses(
    bk_text: str,
    pos_text: str,
    neg_text: str,
    max_depth: int = 2,
    high_freq_threshold: float = 0.05,
    max_examples: Optional[int] = None,
    sample_seed: int = 42,
    max_bk_facts: Optional[int] = None,
    jobs: int = 1,
) -> List[Dict]:
    """
    Generate approximate bottom clauses for positive examples.

    No Aleph required.  Works with any standard SWI-Prolog installation.

    Args:
        bk_text:   Background knowledge (facts + optional rules) as raw text.
                   Aleph directives (:- modeh, modeb, determination, etc.)
                   are silently ignored.
        pos_text:  Positive training examples, one Prolog fact per line.
        neg_text:  Negative examples (not used here; kept for API compat).
        max_depth: BFS depth for context collection (default 2).
        high_freq_threshold: Fraction of total facts above which a constant is
                   treated as a "type constant" and not used for BFS expansion
                   (default 0.05 = 5%).  Prevents element symbols (c, h, n …)
                   from exploding the frontier in molecular datasets.

    Returns:
        List of dicts, one per example:
            {
              "example": "uncle(tom, henry)",   # query string
              "head":    "uncle(tom, henry)",   # same (ground head)
              "body":    ["parent(ann, henry)", "male(tom)", ...]
            }
    """
    ground_facts, rules = _parse_bk(bk_text)
    if max_bk_facts is not None and len(ground_facts) > max_bk_facts:
        rng = random.Random(sample_seed)
        ground_facts = rng.sample(ground_facts, max_bk_facts)

    # Parse examples
    examples: List[str] = []
    for line in pos_text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("%"):
            code = re.sub(r"%.*$", "", stripped).strip().rstrip(".")
            if code:
                examples.append(code)

    if not examples:
        logger.warning("No examples found in pos_text")
        return []

    if max_examples is not None and len(examples) > max_examples:
        rng = random.Random(sample_seed)
        examples = rng.sample(examples, max_examples)

    logger.info(
        f"Building bottom clauses: {len(examples)} examples | "
        f"{len(ground_facts)} ground facts | {len(rules)} rules | "
        f"depth={max_depth} | jobs={jobs}"
    )

    if jobs <= 1 or len(examples) <= 1:
        return _build_for_examples(examples, ground_facts, rules, max_depth, high_freq_threshold)

    results: List[Dict] = []
    chunks = _chunk_indices(len(examples), jobs)
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        futures = []
        for start, end in chunks:
            futures.append(executor.submit(
                _worker_build,
                examples[start:end],
                ground_facts,
                rules,
                max_depth,
                high_freq_threshold,
            ))
        for fut in as_completed(futures):
            results.extend(fut.result())
    return results
