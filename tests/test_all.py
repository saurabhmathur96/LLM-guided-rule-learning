"""
Comprehensive test suite for GRAIL core modules and baselines.

Tests cover:
  - grail/evaluator.py: parse_facts, RuleEvaluator, compute_optimal_leaf_values
  - grail/metrics.py: compute_metrics
  - grail/bottom_clauses.py: _parse_pred_arity, _constants_in, _compute_high_freq_consts
  - baselines/neurallp.py: _parse_fact, _facts_to_triples, _build_matrices,
                           _score_chain, _train_weights, NeuralLP end-to-end
  - baselines/alphailp.py: _infer_head, _parse_atom, _extract_candidate_literals,
                           AlphaILP end-to-end
  - baselines/aleph_ilp.py: AlephILP end-to-end
  - baselines/boostsrl.py: BoostSRL end-to-end

Run with:
    python -m pytest tests/test_all.py -v
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from grail.evaluator import parse_facts, RuleEvaluator, compute_optimal_leaf_values
from grail.metrics import compute_metrics


# ===================================================================
# grail/evaluator.py
# ===================================================================

class TestParseFacts:
    """Tests for parse_facts()."""

    def test_simple_facts(self):
        text = "parent(tom, ann).\nmale(tom).\n"
        result = parse_facts(text)
        assert result == ["parent(tom, ann)", "male(tom)"]

    def test_strips_comments(self):
        text = "% this is a comment\nparent(tom, ann). % inline\n"
        result = parse_facts(text)
        assert result == ["parent(tom, ann)"]

    def test_preserves_rules(self):
        """Rules (with :-) should be preserved for RuleEvaluator."""
        text = "father(X, Y) :- parent(X, Y), male(X).\n"
        result = parse_facts(text)
        assert len(result) == 1
        assert ":-" in result[0]

    def test_blank_lines_skipped(self):
        text = "\n\nparent(a, b).\n\n"
        result = parse_facts(text)
        assert result == ["parent(a, b)"]

    def test_empty_input(self):
        assert parse_facts("") == []
        assert parse_facts("\n\n") == []

    def test_strips_trailing_dot(self):
        result = parse_facts("fact(x).\n")
        assert result == ["fact(x)"]
        assert not result[0].endswith(".")


class TestRuleEvaluator:
    """Tests for RuleEvaluator."""

    def test_basic_query(self):
        ev = RuleEvaluator(["parent(tom, ann)", "parent(tom, bob)", "male(tom)"])
        mask = ev.apply_rule(
            "father(X, Y) :- parent(X, Y), male(X)",
            ["father(tom, ann)", "father(tom, bob)", "father(ann, tom)"],
        )
        np.testing.assert_array_equal(mask, [1, 1, 0])

    def test_rule_no_match(self):
        """Rule that doesn't fire for any query returns zeros."""
        # Use unique predicate/constant names to avoid PySwip global state
        # Both body predicates must exist to avoid Prolog existence_error
        ev = RuleEvaluator(["knows2(alice3, bob3)", "likes2(charlie3, dave3)"])
        mask = ev.apply_rule(
            "trusts2(X, Y) :- knows2(X, Y), likes2(X, Y)",
            ["trusts2(alice3, bob3)"],  # knows2 matches but likes2 doesn't
        )
        np.testing.assert_array_equal(mask, [0])

    def test_weighted_rule(self):
        ev = RuleEvaluator(["parent(tom, ann)", "male(tom)"])
        vals = ev.apply_weighted_rule(
            "father(X, Y) :- parent(X, Y), male(X)",
            w0=-0.5, w1=0.8,
            queries=["father(tom, ann)", "father(ann, tom)"],
        )
        np.testing.assert_allclose(vals, [0.8, -0.5])


class TestComputeOptimalLeafValues:
    """Tests for compute_optimal_leaf_values."""

    def test_basic(self):
        residuals = np.array([0.5, 0.5, -0.5, -0.5])
        mask = np.array([1, 1, 0, 0])
        w0, w1 = compute_optimal_leaf_values(residuals, mask)
        assert w1 == pytest.approx(0.5)
        assert w0 == pytest.approx(-0.5)

    def test_all_covered(self):
        residuals = np.array([0.3, 0.7])
        mask = np.array([1, 1])
        w0, w1 = compute_optimal_leaf_values(residuals, mask)
        assert w1 == pytest.approx(0.5)
        assert w0 == 0.0  # no uncovered examples

    def test_nan_guard(self):
        """NaN residuals should produce 0.0 leaf values, not NaN."""
        residuals = np.array([np.nan, 0.5])
        mask = np.array([1, 0])
        w0, w1 = compute_optimal_leaf_values(residuals, mask)
        assert w0 == pytest.approx(0.5)
        assert not np.isnan(w1)  # NaN guarded


# ===================================================================
# grail/metrics.py
# ===================================================================

class TestComputeMetrics:
    """Tests for compute_metrics."""

    def test_perfect_predictions(self):
        y = np.array([1, 1, 0, 0])
        p = np.array([0.99, 0.99, 0.01, 0.01])
        m = compute_metrics(y, p)
        assert m["auc_roc"] == pytest.approx(1.0)
        assert m["auc_pr"] == pytest.approx(1.0)
        assert m["log_loss"] < 0.1

    def test_random_predictions(self):
        y = np.array([1, 1, 0, 0])
        p = np.array([0.5, 0.5, 0.5, 0.5])
        m = compute_metrics(y, p)
        assert m["auc_roc"] == pytest.approx(0.5)


# ===================================================================
# grail/bottom_clauses.py
# ===================================================================

class TestParsePredArity:
    """Tests for _parse_pred_arity."""

    def test_simple_fact(self):
        from grail.bottom_clauses import _parse_pred_arity
        assert _parse_pred_arity("parent(tom, ann)") == ("parent", 2)

    def test_unary(self):
        from grail.bottom_clauses import _parse_pred_arity
        assert _parse_pred_arity("male(tom)") == ("male", 1)

    def test_nested_args(self):
        from grail.bottom_clauses import _parse_pred_arity
        assert _parse_pred_arity("foo(a, [1,2,3], b)") == ("foo", 3)

    def test_zero_arity(self):
        from grail.bottom_clauses import _parse_pred_arity
        result = _parse_pred_arity("halt()")
        assert result == ("halt", 0)

    def test_rule_head(self):
        from grail.bottom_clauses import _parse_pred_arity
        result = _parse_pred_arity("father(X, Y) :- parent(X, Y), male(X)")
        assert result == ("father", 2)


class TestConstantsIn:
    """Tests for _constants_in."""

    def test_simple(self):
        from grail.bottom_clauses import _constants_in
        result = _constants_in("parent(tom, ann)")
        assert "tom" in result
        assert "ann" in result
        assert "parent" not in result

    def test_numeric_skipped(self):
        from grail.bottom_clauses import _constants_in
        result = _constants_in("atm(d1, d1_1, c, 22, -0.117)")
        assert "d1" in result
        assert "c" in result


class TestHighFreqConsts:
    """Tests for _compute_high_freq_consts."""

    def test_basic(self):
        from grail.bottom_clauses import _compute_high_freq_consts
        facts = [
            "atm(d1, a1, c, 22, 0)",
            "atm(d2, a2, c, 22, 0)",
            "atm(d3, a3, c, 22, 0)",
            "bond(d1, a1, a4, 7)",
        ]
        # c and 22 appear in 3/4 = 75% of facts (above 5% threshold)
        high = _compute_high_freq_consts(facts, threshold_frac=0.05)
        assert "c" in high


# ===================================================================
# baselines/neurallp.py
# ===================================================================

class TestNeuralLPParseFact:
    """Tests for neurallp._parse_fact."""

    def test_simple(self):
        from baselines.neurallp import _parse_fact
        assert _parse_fact("parent(tom, ann)") == ("parent", ["tom", "ann"])

    def test_filters_rules(self):
        from baselines.neurallp import _parse_fact
        assert _parse_fact("father(X,Y) :- parent(X,Y), male(X)") is None

    def test_unary(self):
        from baselines.neurallp import _parse_fact
        assert _parse_fact("male(tom)") == ("male", ["tom"])


class TestFactsToTriples:
    """Tests for neurallp._facts_to_triples."""

    def test_binary(self):
        from baselines.neurallp import _facts_to_triples
        triples = _facts_to_triples(["parent(tom, ann)"], add_inverses=False)
        assert ("tom", "parent", "ann") in triples

    def test_inverse(self):
        from baselines.neurallp import _facts_to_triples
        triples = _facts_to_triples(["parent(tom, ann)"], add_inverses=True)
        assert ("tom", "parent", "ann") in triples
        assert ("ann", "parent_inv", "tom") in triples

    def test_unary(self):
        from baselines.neurallp import _facts_to_triples
        triples = _facts_to_triples(["male(tom)"], add_inverses=False)
        assert ("tom", "is_male", "male_true") in triples

    def test_ternary(self):
        from baselines.neurallp import _facts_to_triples
        triples = _facts_to_triples(["taughtBy(cs101, prof1, fall)"],
                                     add_inverses=False)
        assert ("cs101", "taughtBy", "prof1") in triples
        assert ("prof1", "taughtBy_2", "fall") in triples

    def test_filters_rules(self):
        from baselines.neurallp import _facts_to_triples
        triples = _facts_to_triples(
            ["father(X,Y) :- parent(X,Y), male(X)"],
            add_inverses=False,
        )
        assert len(triples) == 0


class TestNeuralLPRuleFormatting:
    """Tests for converting NeuralLP chains back to Prolog rules."""

    def test_higher_arity_chain_collapses_to_original_predicate(self):
        from baselines.neurallp import _chain_to_prolog

        rule = _chain_to_prolog(
            ("atm", "atm_2", "atm_3", "atm_4"),
            "active",
            1,
            predicate_arities={"atm": 5},
        )

        assert rule == "active(A) :- atm(A, V0, V1, V2, V3)"

    def test_higher_arity_partial_inverse_uses_original_arity(self):
        from baselines.neurallp import _chain_to_prolog

        rule = _chain_to_prolog(
            ("atm_3_inv",),
            "target",
            2,
            predicate_arities={"atm": 5},
        )

        assert rule == "target(A, B) :- atm(E0, E1, B, A, E2)"

    def test_operator_chain_uses_same_higher_arity_formatter(self):
        from baselines.neurallp import _operator_chain_to_prolog

        rule = _operator_chain_to_prolog(
            [2, 1, 0],
            ["atm", "atm_2", "atm_3"],
            3,
            "active",
            1,
            predicate_arities={"atm": 4},
        )

        assert rule == "active(A) :- atm(A, V0, V1, V2)"


class TestBuildMatrices:
    """Tests for neurallp._build_matrices."""

    def test_basic(self):
        from baselines.neurallp import _build_matrices
        triples = [("a", "r", "b"), ("b", "r", "c")]
        eidx, ridx, mats = _build_matrices(triples)
        assert "a" in eidx
        assert "r" in ridx
        assert mats["r"].shape == (3, 3)
        # a -> b via r
        assert mats["r"][eidx["a"], eidx["b"]] == 1.0
        # b -> c via r
        assert mats["r"][eidx["b"], eidx["c"]] == 1.0
        # a -> c should be 0 (not direct)
        assert mats["r"][eidx["a"], eidx["c"]] == 0.0


class TestScoreChain:
    """Tests for neurallp._score_chain."""

    def test_single_hop(self):
        from baselines.neurallp import _build_matrices, _score_chain, _build_example_vecs
        from scipy.sparse import csr_matrix
        triples = [("a", "r", "b"), ("c", "r", "d")]
        eidx, _, mats = _build_matrices(triples)
        n = len(eidx)
        # Start from a, target b: should score 1
        start = csr_matrix(([1.0], ([0], [eidx["a"]])), shape=(1, n))
        target = csr_matrix(([1.0], ([0], [eidx["b"]])), shape=(1, n))
        score = _score_chain(("r",), mats, start, target, n)
        assert score[0] == pytest.approx(1.0)

    def test_two_hop(self):
        from baselines.neurallp import _build_matrices, _score_chain
        from scipy.sparse import csr_matrix
        triples = [("a", "r1", "b"), ("b", "r2", "c")]
        eidx, _, mats = _build_matrices(triples)
        n = len(eidx)
        start = csr_matrix(([1.0], ([0], [eidx["a"]])), shape=(1, n))
        target = csr_matrix(([1.0], ([0], [eidx["c"]])), shape=(1, n))
        score = _score_chain(("r1", "r2"), mats, start, target, n)
        assert score[0] == pytest.approx(1.0)

    def test_missing_relation(self):
        from baselines.neurallp import _build_matrices, _score_chain
        from scipy.sparse import csr_matrix
        triples = [("a", "r1", "b")]
        eidx, _, mats = _build_matrices(triples)
        n = len(eidx)
        start = csr_matrix(([1.0], ([0], [eidx["a"]])), shape=(1, n))
        target = csr_matrix(([1.0], ([0], [eidx["b"]])), shape=(1, n))
        score = _score_chain(("nonexistent",), mats, start, target, n)
        assert score[0] == pytest.approx(0.0)


class TestTrainWeights:
    """Tests for neurallp._train_weights."""

    def test_perfect_separation(self):
        from baselines.neurallp import _train_weights
        # Chain 0: fires on positives only → should get positive weight
        # Chain 1: fires on negatives only → should get negative weight
        S = np.array([
            [1, 1, 1, 0, 0, 0],  # chain 0
            [0, 0, 0, 1, 1, 1],  # chain 1
        ], dtype=np.float64)
        y = np.array([1, 1, 1, 0, 0, 0], dtype=np.float64)
        w, b = _train_weights(S, y, lr=0.1, epochs=500, l2=1e-4)
        assert w[0] > 0, "Chain correlated with positive should have positive weight"
        assert w[1] < 0, "Chain correlated with negative should have negative weight"

    def test_zero_features(self):
        from baselines.neurallp import _train_weights
        S = np.zeros((3, 6), dtype=np.float64)
        y = np.array([1, 1, 1, 0, 0, 0], dtype=np.float64)
        w, b = _train_weights(S, y, lr=0.1, epochs=100)
        # With no chain signal, weights should stay near zero
        assert np.all(np.abs(w) < 1.0)


class TestNeuralLPEndToEnd:
    """End-to-end tests for NeuralLP on small synthetic data."""

    def test_kinship_like(self):
        """Binary target with clear chain pattern.

        Uses rnn_state_size=32 (smaller than the paper's 128) because this
        synthetic dataset has only 4 examples and 8 entities.  Large hidden
        sizes with lr=0.01 converge correctly; with rnn_state_size=128 the
        model would need lr≤0.001 (original paper's default).
        """
        from baselines.neurallp import NeuralLP
        facts = [
            "parent(a, b)", "parent(a, c)", "parent(b, d)", "parent(b, e)",
            "sibling(a, x)", "sibling(x, a)", "parent(x, f)", "parent(x, g)",
        ]
        # uncle(a, f) because sibling(a, x) and parent(x, f)
        # uncle(a, g) because sibling(a, x) and parent(x, g)
        examples = ["uncle(a, f)", "uncle(a, g)", "uncle(b, d)", "uncle(c, e)"]
        labels = np.array([1, 1, 0, 0], dtype=np.float64)

        model = NeuralLP(max_depth=2, max_chains=50, epochs=300, lr=0.01,
                         rnn_state_size=32)
        model.fit(facts, examples, labels)
        proba = model.predict_proba(facts, examples)

        assert proba.shape == (4,)
        assert all(0 <= p <= 1 for p in proba)
        # Positives should score higher than negatives
        assert proba[0] > proba[2] or proba[1] > proba[3]

    def test_unary_target(self):
        """Unary target: active(X)."""
        from baselines.neurallp import NeuralLP
        facts = [
            "has_ring(d1)", "has_ring(d2)", "has_ring(d3)",
            "no_ring(d4)", "no_ring(d5)",
        ]
        examples = ["active(d1)", "active(d2)", "active(d3)",
                     "active(d4)", "active(d5)"]
        labels = np.array([1, 1, 1, 0, 0], dtype=np.float64)

        model = NeuralLP(max_depth=1, max_chains=20, epochs=200, lr=0.01,
                         rnn_state_size=32)
        model.fit(facts, examples, labels)
        proba = model.predict_proba(facts, examples)

        assert proba.shape == (5,)


# ===================================================================
# baselines/alphailp.py
# ===================================================================

class TestAlphaILPHelpers:
    """Tests for AlphaILP helper functions."""

    def test_infer_head(self):
        from baselines.aleph_ilp import _infer_head
        examples = ["active(d1)", "active(d2)"]
        labels = np.array([1, 1])
        head = _infer_head(examples, labels)
        assert head == "active(A)"

    def test_infer_head_binary(self):
        from baselines.aleph_ilp import _infer_head
        examples = ["uncle(tom, ann)"]
        labels = np.array([1])
        head = _infer_head(examples, labels)
        assert head == "uncle(A,B)"

    def test_parse_atom(self):
        from baselines.aleph_ilp import _parse_atom
        pred, args = _parse_atom("parent(tom, ann)")
        assert pred == "parent"
        assert args == ["tom", "ann"]


# ===================================================================
# End-to-end baseline tests on real data
# ===================================================================

class TestBaselineOnKinship:
    """End-to-end tests on kinship dataset (quick sanity check)."""

    @pytest.fixture(autouse=True)
    def setup(self):
        kinship_dir = Path(__file__).parent.parent / "data" / "kinship"
        if not kinship_dir.exists():
            pytest.skip("kinship dataset not found")
        self.train_path = kinship_dir / "train"
        self.test_path = kinship_dir / "test"
        self.model_path = kinship_dir / "model"

    def _load_data(self):
        train_facts = parse_facts((self.train_path / "bk.pl").read_text())
        pos_bc = json.loads((self.model_path / "pos_bc.json").read_text())
        neg_bc = json.loads((self.model_path / "neg_bc.json").read_text())
        bc = pos_bc + neg_bc
        labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
        examples = [e["example"] for e in bc]
        return train_facts, examples, labels, pos_bc, neg_bc, bc

    def test_aleph_ilp(self):
        from baselines.aleph_ilp import AlephILP
        train_facts, examples, labels, pos_bc, neg_bc, bc = self._load_data()
        evaluator = RuleEvaluator(train_facts)

        model = AlephILP(max_rules=3, beam_width=3, max_body_literals=2)
        model.fit(evaluator, examples, labels, pos_bc)

        assert len(model.rules) >= 1
        test_facts = parse_facts((self.test_path / "bk.pl").read_text())
        test_pos = parse_facts((self.test_path / "pos.pl").read_text())
        test_neg = parse_facts((self.test_path / "neg.pl").read_text())
        test_eval = RuleEvaluator(test_facts)
        proba = model.predict_proba(test_eval, test_pos + test_neg)
        assert proba.shape == (len(test_pos) + len(test_neg),)
        assert np.all((proba >= 0) & (proba <= 1))

    def test_alphailp(self):
        from baselines.alphailp import AlphaILP
        train_facts, examples, labels, pos_bc, neg_bc, bc = self._load_data()
        evaluator = RuleEvaluator(train_facts)

        model = AlphaILP(pool_size=10, beam_width=3, max_body_literals=2, epochs=100)
        model.fit(evaluator, examples, labels, pos_bc)

        assert len(model.clauses) >= 1
        test_facts = parse_facts((self.test_path / "bk.pl").read_text())
        test_pos = parse_facts((self.test_path / "pos.pl").read_text())
        test_neg = parse_facts((self.test_path / "neg.pl").read_text())
        test_eval = RuleEvaluator(test_facts)
        proba = model.predict_proba(test_eval, test_pos + test_neg)
        assert proba.shape == (len(test_pos) + len(test_neg),)
        assert np.all((proba >= 0) & (proba <= 1))

    def test_neurallp(self):
        from baselines.neurallp import NeuralLP
        train_facts, examples, labels, pos_bc, neg_bc, bc = self._load_data()

        # Materialise derived facts from BCs
        bc_body_facts = list({lit for e in bc for lit in e.get("body", [])})
        train_extended = list(set(train_facts) | set(bc_body_facts))

        model = NeuralLP(max_depth=2, max_chains=50, epochs=200, lr=0.01)
        model.fit(train_extended, examples, labels)

        assert len(model.chains_) >= 1
        proba = model.predict_proba(train_extended, examples)
        assert proba.shape == (len(examples),)
        assert np.all((proba >= 0) & (proba <= 1))

    def test_boosted_rdn(self):
        """BoostedRDN (srlearn) runs end-to-end on kinship and discriminates."""
        pytest.importorskip("srlearn")
        from baselines.boosted_rdn import BoostedRDN
        kinship_dir = Path(__file__).parent.parent / "data" / "kinship"

        model = BoostedRDN(n_estimators=5, max_tree_depth=3)
        try:
            model.fit(
                train_bk_text=(kinship_dir / "train" / "bk.pl").read_text(),
                train_pos_text=(kinship_dir / "train" / "pos.pl").read_text(),
                train_neg_text=(kinship_dir / "train" / "neg.pl").read_text(),
                target="uncle",
            )
        except (OSError, RuntimeError) as e:
            pytest.skip(f"srlearn/Java unavailable: {e}")

        proba = model.predict_proba(
            test_bk_text=(kinship_dir / "test" / "bk.pl").read_text(),
            test_pos_text=(kinship_dir / "test" / "pos.pl").read_text(),
            test_neg_text=(kinship_dir / "test" / "neg.pl").read_text(),
        )
        test_pos = parse_facts((kinship_dir / "test" / "pos.pl").read_text())
        n_pos = len(test_pos)
        assert proba.shape[0] >= n_pos
        assert np.all((proba >= 0) & (proba <= 1))
        # Positive examples should on average score higher than negatives
        assert proba[:n_pos].mean() > proba[n_pos:].mean()

    def test_boosted_rrt(self):
        """BoostedRRT: grows trees, assigns non-trivial probabilities."""
        from baselines.boostsrl import BoostedRRT, _grow_rrt, _apply_rrt, _rrt_leaf_rules
        from grail.config import ExperimentConfig
        train_facts, examples, labels, pos_bc, neg_bc, bc = self._load_data()
        evaluator = RuleEvaluator(train_facts)
        config = ExperimentConfig.from_yaml(
            str(Path(__file__).parent.parent / "configs" / "kinship.yaml")
        )

        model = BoostedRRT(config, max_tree_depth=2, min_leaf=1)
        model.fit_init(labels)

        # Run 3 boosting steps
        grown = 0
        for _ in range(5):
            tree = model.step(evaluator, examples, bc, labels)
            if tree is not None:
                grown += 1
            if grown >= 3:
                break

        assert grown >= 1, "BoostedRRT should grow at least one tree"
        assert len(model._trees) == grown

        # Predictions should be valid probabilities
        proba = model.predict_proba(evaluator, examples)
        assert proba.shape == (len(examples),)
        assert np.all((proba >= 0) & (proba <= 1))
        # Should not be all the same value (tree must have found splits)
        assert proba.std() > 1e-4, "Predictions should vary across examples"

        # rule_summary should list leaves
        summary = model.rule_summary()
        assert len(summary) >= grown  # at least one leaf per tree

        # save / load round-trip
        import tempfile, json as _json
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            tmp = f.name
        model.save(tmp)
        state = _json.loads(open(tmp).read())
        assert state["F0"] == model.F0
        assert len(state["trees"]) == len(model._trees)

    def test_rrt_node_structure(self):
        """_grow_rrt produces valid tree structure."""
        from baselines.boostsrl import _grow_rrt, _apply_rrt, _rrt_leaf_rules, _rrt_to_dict, _rrt_from_dict
        train_facts, examples, labels, pos_bc, neg_bc, bc = self._load_data()
        evaluator = RuleEvaluator(train_facts)

        # Extract some candidate literals
        from baselines.aleph_ilp import _extract_candidate_literals
        from grail.evaluator import parse_facts
        lits = _extract_candidate_literals(pos_bc[:4])
        if not lits:
            pytest.skip("No candidate literals available")

        head = "uncle(A,B)"
        residuals = np.random.default_rng(0).uniform(-0.5, 0.5, len(examples))
        active = np.arange(len(examples))

        tree = _grow_rrt(head, examples, residuals, evaluator, lits,
                          [], active, 0, max_depth=2, min_leaf=1)

        # Tree must be valid
        assert tree is not None
        # apply_rrt must return one value per example
        vals = _apply_rrt(tree, head, evaluator, examples)
        assert vals.shape == (len(examples),)

        # round-trip serialisation
        d = _rrt_to_dict(tree)
        tree2 = _rrt_from_dict(d)
        vals2 = _apply_rrt(tree2, head, evaluator, examples)
        np.testing.assert_allclose(vals, vals2)


# ===================================================================
# Numerical stability and edge cases
# ===================================================================

class TestNumericalStability:
    """Tests for numerical edge cases."""

    def test_sigmoid_extreme_values(self):
        """Ensure predict_proba handles extreme logits."""
        from scipy.special import expit
        # Very large positive
        assert expit(100.0) == pytest.approx(1.0, abs=1e-10)
        # Very large negative
        assert expit(-100.0) == pytest.approx(0.0, abs=1e-10)

    def test_neurallp_empty_chains(self):
        """NeuralLP with no valid chains should predict 0.5."""
        from baselines.neurallp import NeuralLP
        model = NeuralLP(max_depth=1, max_chains=10)
        # No facts → no chains → fallback to 0.5
        model.fit([], ["active(d1)", "active(d2)"],
                  np.array([1.0, 0.0]))
        proba = model.predict_proba([], ["active(d1)"])
        assert proba[0] == pytest.approx(0.5)

    def test_leaf_values_all_same_class(self):
        """compute_optimal_leaf_values with all same class."""
        residuals = np.array([0.5, 0.5, 0.5])
        mask = np.array([1, 0, 0])
        w0, w1 = compute_optimal_leaf_values(residuals, mask)
        assert w1 == pytest.approx(0.5)
        assert w0 == pytest.approx(0.5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
