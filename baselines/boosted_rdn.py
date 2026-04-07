"""
BoostedRDN baseline using the srlearn package.

Wraps srlearn's BoostedRDNClassifier (a Python interface to the Java
BoostSRL / SRLBoost jar by the StARLinG lab) in the GRAIL baseline API so
we can compare it head-to-head against our other differentiable and
symbolic ILP methods.

srlearn implements Natarajan et al.'s "Boosted Relational Dependency
Networks" (MLJ 2012) — functional gradient boosting where each weak
learner is a first-order Relational Regression Tree grown over the
background knowledge.  It is the reference implementation used by most
BoostSRL papers.

Paper role:
  BoostSRL reference implementation.  Contrasts with:
    GRAIL:      iterative LLM-guided boosting
    BoostedRRT: our Python re-implementation of the same idea
    AlephILP:   sequential covering (non-boosting)
  If GRAIL matches or beats BoostSRL-ref, the LLM-guided candidate
  generation replaces Java-side exhaustive tree search.

Requirements:
  pip install srlearn
  Java 8+ on PATH (srlearn ships BoostSRL.jar / SRLBoost.jar).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# srlearn compatibility shim
# ---------------------------------------------------------------------------

def _patch_srlearn_sklearn_compat() -> None:
    """
    srlearn 0.5.5 predates sklearn 1.6's __sklearn_tags__ requirement.
    Patching BoostedRDNClassifier with a dummy tags attribute lets
    check_is_fitted succeed.  Idempotent.
    """
    try:
        from srlearn.base import BaseBoostedRelationalModel
    except ImportError:
        return
    if hasattr(BaseBoostedRelationalModel, "__sklearn_tags__"):
        return

    def _tags(self):
        from sklearn.utils._tags import Tags, TargetTags, InputTags, ClassifierTags
        return Tags(
            estimator_type="classifier",
            target_tags=TargetTags(required=True),
            transformer_tags=None,
            classifier_tags=ClassifierTags(),
            regressor_tags=None,
            input_tags=InputTags(),
        )

    BaseBoostedRelationalModel.__sklearn_tags__ = _tags  # type: ignore[attr-defined]


def _make_redirected_filesystem(output_dir: Path):
    """
    Build a srlearn FileSystem rooted at `output_dir` instead of inside
    the installed package.  srlearn's default FileSystem writes
    train_output.txt / test_output.txt / train/ / test/ / models/ under
    `<site-packages>/srlearn/bsrl_data/dataN/` — fine for one-off use,
    but pollutes the installed package and breaks reproducibility.

    We allocate a fresh `dataN` subdirectory under `output_dir/bsrl_data/`
    and wire `BoostSRLFiles` at that path, while keeping the JAR pointers
    aimed at the installed package (where BoostSRL.jar / SRLBoost.jar live).
    """
    from srlearn.system_manager import BoostSRLFiles, FileSystem
    import srlearn

    jar_root = Path(srlearn.__file__).parent  # where the .jars live
    data_root = Path(output_dir) / "bsrl_data"
    data_root.mkdir(parents=True, exist_ok=True)

    # Allocate a fresh dataN directory so concurrent runs don't collide
    n = 0
    while (data_root / f"data{n}").exists():
        n += 1
    directory = data_root / f"data{n}"
    directory.mkdir(parents=True)

    fs = FileSystem.__new__(FileSystem)  # bypass __init__ to avoid pkg write
    fs.files = BoostSRLFiles(directory, jar_root)
    fs.files.TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    fs.files.TEST_DIR.mkdir(parents=True, exist_ok=True)

    # Neutralize the destructor — we want the files to persist for the user.
    # srlearn.FileSystem.__del__ blindly rmtree's the directory on GC.
    def _noop_del(self):
        pass
    fs.__class__ = type("_PersistentFileSystem", (FileSystem,), {"__del__": _noop_del})
    return fs


def _ensure_large_jvm_stack(min_stack: str = "64m") -> None:
    """
    BoostSRL's recursive FOPC unification blows the default JVM stack on
    mid-size KGs (many relations → many mode combinations).  Prepend
    `-Xss<min_stack>` to JAVA_TOOL_OPTIONS so the child `java -jar` that
    srlearn spawns inherits a larger stack.  Idempotent.
    """
    key = "JAVA_TOOL_OPTIONS"
    existing = os.environ.get(key, "")
    if "-Xss" in existing:
        return
    flag = f"-Xss{min_stack}"
    os.environ[key] = f"{flag} {existing}".strip()


# ---------------------------------------------------------------------------
# Prolog fact parsing / mode inference
# ---------------------------------------------------------------------------

_FACT_RE = re.compile(r"^([a-z][a-zA-Z0-9_]*)\s*\(([^)]*)\)\s*\.?\s*$")


def _parse_prolog_lines(text: str) -> List[str]:
    """Strip Prolog comments / blank lines, keep trailing dots."""
    out: List[str] = []
    for line in text.splitlines():
        s = re.sub(r"%.*$", "", line).strip()
        if not s:
            continue
        if not s.endswith("."):
            s = s + "."
        out.append(s)
    return out


def _predicate_arities(facts: List[str]) -> Dict[str, int]:
    """Scan facts and return {predicate: arity}. Skips malformed lines."""
    preds: Dict[str, int] = {}
    for f in facts:
        m = _FACT_RE.match(f)
        if not m:
            continue
        name, body = m.group(1), m.group(2)
        # Count top-level commas (no nested terms in ground facts)
        arity = 1 if not body.strip() else body.count(",") + 1
        if name not in preds:
            preds[name] = arity
        elif preds[name] != arity:
            logger.debug(
                f"  predicate {name} has mixed arity "
                f"{preds[name]} vs {arity}; keeping first"
            )
    return preds


def _infer_modes(
    target: str,
    target_arity: int,
    bk_arities: Dict[str, int],
) -> List[str]:
    """
    Generate BoostSRL mode declarations automatically.

    For binary BK predicates we emit only `(+,-)` and `(-,+)` (the two
    traversal directions) — the full Cartesian {+,-}² set is redundant and
    explodes BoostSRL's Java-side unification search, which can OOM or
    stack-overflow on KGs with many relations.
    For unary / higher-arity predicates we fall back to all-input / all-output.
    Entity type is fixed to a generic `ent`.
    """
    modes: List[str] = []
    modes.append(f"{target}(" + ",".join(["+ent"] * target_arity) + ").")
    for pred, arity in sorted(bk_arities.items()):
        if pred == target:
            continue
        if arity == 2:
            modes.append(f"{pred}(+ent,-ent).")
            modes.append(f"{pred}(-ent,+ent).")
        else:
            modes.append(f"{pred}(" + ",".join(["+ent"] * arity) + ").")
            modes.append(f"{pred}(" + ",".join(["-ent"] * arity) + ").")
    return modes


_RESULT_LINE_RE = re.compile(
    r"^\s*(!?)\s*[a-z][a-zA-Z0-9_]*\([^)]*\)\s+([-+0-9.eE]+)\s*$"
)


def _parse_srlearn_results(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse srlearn's results_<target>.db file.

    Format (one example per line):
        target(a,b) 0.87    <-- positive example, P(target | example)
        !target(c,d) 0.12   <-- negative example, reported as P(negated)
                                i.e. 1 - P(target | example)

    Returns (pos_probs, neg_probs) in the order the examples were written,
    with neg_probs already converted to P(target) = 1 - P(!target).
    """
    pos_probs: List[float] = []
    neg_probs: List[float] = []
    text = path.read_text()
    for line in text.splitlines():
        m = _RESULT_LINE_RE.match(line)
        if not m:
            continue
        is_neg, value = m.group(1) == "!", float(m.group(2))
        if is_neg:
            neg_probs.append(1.0 - value)
        else:
            pos_probs.append(value)
    return np.array(pos_probs), np.array(neg_probs)


# ---------------------------------------------------------------------------
# BoostedRDN wrapper
# ---------------------------------------------------------------------------

class BoostedRDN:
    """
    srlearn.BoostedRDNClassifier wrapped in the GRAIL baseline API.

    Args:
        n_estimators:    Number of boosting rounds (trees). Default 10.
        node_size:       Max literals per internal tree node. Default 2.
        max_tree_depth:  Depth of each Relational Regression Tree. Default 3.
        neg_pos_ratio:   Subsampling ratio (srlearn internal). Default 2.
    """

    def __init__(
        self,
        n_estimators: int = 10,
        node_size: int = 2,
        max_tree_depth: int = 3,
        neg_pos_ratio: int = 2,
        output_dir: Optional[Path] = None,
    ):
        self.n_estimators = n_estimators
        self.node_size = node_size
        self.max_tree_depth = max_tree_depth
        self.neg_pos_ratio = neg_pos_ratio
        # If set, all srlearn work files (train_output.txt, test_output.txt,
        # train/test dirs, learned models/trees, dot files) are written
        # under `<output_dir>/bsrl_data/dataN/` instead of polluting the
        # installed srlearn package.
        self.output_dir: Optional[Path] = (
            Path(output_dir) if output_dir is not None else None
        )

        self._model = None
        self._target: str = ""
        self._modes: List[str] = []
        self.trees_: List[str] = []
        self.train_prior: float = 0.5

    # ------------------------------------------------------------------
    # Fit / predict
    # ------------------------------------------------------------------

    def fit(
        self,
        train_bk_text: str,
        train_pos_text: str,
        train_neg_text: str,
        target: str,
    ) -> None:
        """
        Train via BoostSRL on raw Prolog text (bk.pl / pos.pl / neg.pl).

        The target predicate is passed separately because srlearn needs
        it without argument lists.
        """
        try:
            from srlearn.rdn import BoostedRDNClassifier
            from srlearn import Background, Database
        except ImportError as e:
            raise ImportError(
                "srlearn is required. Install with: pip install srlearn "
                "(also needs Java 8+ on PATH)"
            ) from e

        _patch_srlearn_sklearn_compat()
        _ensure_large_jvm_stack()

        bk_facts = _parse_prolog_lines(train_bk_text)
        pos_facts = _parse_prolog_lines(train_pos_text)
        neg_facts = _parse_prolog_lines(train_neg_text)

        n_pos, n_neg = len(pos_facts), len(neg_facts)
        self.train_prior = (n_pos + 1) / (n_pos + n_neg + 2)
        self._target = target

        # Determine target arity from positive examples
        tgt_arities = _predicate_arities(pos_facts)
        target_arity = tgt_arities.get(target, 2)

        bk_arities = _predicate_arities(bk_facts)
        self._modes = _infer_modes(target, target_arity, bk_arities)

        logger.info(
            f"BoostedRDN: {n_pos} pos / {n_neg} neg / {len(bk_facts)} bk | "
            f"target={target}/{target_arity} | "
            f"{len(bk_arities)} BK predicates | {len(self._modes)} modes | "
            f"n_trees={self.n_estimators}"
        )

        db = Database()
        db.pos = pos_facts
        db.neg = neg_facts
        db.facts = bk_facts

        bg = Background(
            modes=self._modes,
            use_std_logic_variables=False,
            use_prolog_variables=True,
        )

        self._model = BoostedRDNClassifier(
            background=bg,
            target=target,
            n_estimators=self.n_estimators,
            node_size=self.node_size,
            max_tree_depth=self.max_tree_depth,
            neg_pos_ratio=self.neg_pos_ratio,
        )

        # Redirect srlearn's work directory into our experiment output
        # folder.  BoostedRDNClassifier.fit() starts by calling
        # self._check_params(), which allocates a default FileSystem
        # under the installed package — so we pre-run _check_params,
        # swap the FileSystem for one rooted at output_dir, and stub
        # _check_params so fit() doesn't overwrite our replacement.
        if self.output_dir is not None:
            self._model._check_params()
            default_dir = self._model.file_system.files.DIRECTORY
            # Drop the auto-allocated default directory inside the package.
            # Also detach the default FileSystem's destructor before GC so
            # it can't blindly rmtree a path that may already be gone.
            self._model.file_system.__class__ = type(
                "_NoopDel",
                (type(self._model.file_system),),
                {"__del__": lambda self: None},
            )
            shutil.rmtree(default_dir, ignore_errors=True)

            self._model.file_system = _make_redirected_filesystem(self.output_dir)
            self._model._check_params = lambda: None
            logger.info(
                f"  srlearn work dir: "
                f"{self._model.file_system.files.DIRECTORY}"
            )

        self._model.fit(db)

        # Best effort: capture the learned trees for rule_summary().
        try:
            self.trees_ = [str(t) for t in getattr(self._model, "estimators_", [])]
        except Exception:
            self.trees_ = []

    def predict_proba(
        self,
        test_bk_text: str,
        test_pos_text: str,
        test_neg_text: str,
    ) -> np.ndarray:
        """
        Return positive-class probability for [test_pos..., test_neg...].

        Works around srlearn 0.5.5's broken predict_proba (which calls
        np.loadtxt with a two-character delimiter).  We re-run inference
        through the private _run_inference helper, then parse the
        `results_<target>.db` file directly.
        """
        if self._model is None:
            raise RuntimeError("Must call fit() before predict_proba()")

        _patch_srlearn_sklearn_compat()
        _ensure_large_jvm_stack()
        from srlearn import Database

        bk_facts = _parse_prolog_lines(test_bk_text)
        pos_facts = _parse_prolog_lines(test_pos_text)
        neg_facts = _parse_prolog_lines(test_neg_text)

        db = Database()
        db.pos = pos_facts
        db.neg = neg_facts
        db.facts = bk_facts

        # Run inference without invoking the broken parser
        self._model._run_inference(db)

        results_path = self._model.file_system.files.TEST_DIR.joinpath(
            f"results_{self._target}.db"
        )
        pos_probs, neg_probs = _parse_srlearn_results(Path(results_path))

        # Align to [test_pos..., test_neg...] ordering expected by callers.
        # srlearn writes one line per example in the order it was asserted;
        # we preserved that order (pos then neg) when building the Database.
        n_pos, n_neg = len(pos_facts), len(neg_facts)
        if len(pos_probs) != n_pos or len(neg_probs) != n_neg:
            logger.warning(
                f"BoostedRDN: parsed {len(pos_probs)} pos / {len(neg_probs)} "
                f"neg probs, expected {n_pos} / {n_neg}; padding with prior"
            )
            out = np.full(n_pos + n_neg, self.train_prior)
            out[: min(n_pos, len(pos_probs))] = pos_probs[: min(n_pos, len(pos_probs))]
            out[n_pos : n_pos + min(n_neg, len(neg_probs))] = (
                neg_probs[: min(n_neg, len(neg_probs))]
            )
            return out

        return np.concatenate([pos_probs, neg_probs]).astype(np.float64)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def rule_summary(self) -> List[Dict]:
        """Return a serializable summary of the learned trees."""
        return [
            {"tree_index": i, "tree": t}
            for i, t in enumerate(self.trees_)
        ]
