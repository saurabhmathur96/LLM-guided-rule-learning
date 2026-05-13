import re
from pyswip import Prolog
from typing import List, Tuple
import numpy as np
from sklearn.metrics import mean_squared_error

def parse_facts(text: str) -> List[str]:
    """Extract Prolog facts from raw text."""
    return [
        fact.strip().rstrip('.')
        for fact in re.findall(r'[^\n%][^\n]*\.', text)
    ]



def _predicate_signature(term: str) -> str:
    """Extract 'name/arity' from a Prolog term like 'sameauthor(a,b)' -> 'sameauthor/2'."""
    m = re.match(r'(\w+)\(([^)]*)\)', term.strip().rstrip('.'))
    if m:
        arity = len(m.group(2).split(','))
        return f"{m.group(1)}/{arity}"
    return None


class RuleEvaluator:
    def __init__(self, facts, library_path=None, examples=None):
        self.prolog = Prolog()

        if library_path is not None:
            self.prolog.consult(library_path)

        self.facts = facts
        for fact in facts:
            self.prolog.assertz(fact.rstrip('.'))

        # Declare predicates from examples as dynamic so that
        # queries for undefined predicates fail gracefully
        if examples:
            declared = set()
            for ex in examples:
                sig = _predicate_signature(ex)
                if sig and sig not in declared:
                    declared.add(sig)
                    try:
                        list(self.prolog.query(f"dynamic({sig})"))
                    except Exception:
                        pass 
    
    def apply_rule(self, rule_string: str, queries: List[str]):
        self.prolog.assertz(rule_string.rstrip('.'))
        predictions = [1 if list(self.prolog.query(q.rstrip('.'), maxresult=1)) else 0 for q in queries ]
        self.prolog.retract(rule_string.rstrip('.'))
        return np.array(predictions).astype(int)
    
    def apply_weighted_rule(self, rule_string: str, w0: float, w1: float, queries: List[str]):
        binary_predictions = self.apply_rule(rule_string, queries)
        result = (binary_predictions == 0) * w0 + (binary_predictions == 1) * w1
        return result


def compute_optimal_leaf_values(
    residuals: np.ndarray,
    binary_predictions: np.ndarray,
) -> Tuple[float, float]:
    """
    Computes optimal leaf values for a binary decision stump in log-loss
    gradient boosting 

    Args:
        residuals:             Residual labels.
        binary_predictions: Boolean/binary array; 1 where the rule fires.

    Returns:
        (w_false, w_true) — leaf values for rule=False and rule=True.
    """

    covered     = binary_predictions == 1
    not_covered = ~covered

    w_true  = 0 
    if len(residuals[covered]) > 0:
        w_true = residuals[covered].mean()     
    w_false = 0
    if len(residuals[not_covered]) > 0:
        w_false = residuals[not_covered].mean() 

    return w_false, w_true


def find_best_rule(candidates, evaluator, examples, target, prev_prob=None):
    """Evaluates candidate rules and returns the one minimizing MSE on residuals."""
    if prev_prob is None:
        prev_prob = np.zeros(len(target))
    residuals = target - prev_prob
    best_rule = None
    best_weights = None
    min_error = np.inf

    for item in candidates:
        try:
            # print (item["rule"])
            pred_mask = evaluator.apply_rule(item["rule"], examples)

            weights = compute_optimal_leaf_values(residuals, pred_mask)

            # Calculate Error
            p = evaluator.apply_weighted_rule(item["rule"], *weights, examples)
            error = mean_squared_error(residuals, p)
            
            if error < min_error:
                min_error = error
                best_rule = item
                best_weights = weights
                
        except Exception as e:
            print(f"Skipping rule due to evaluation error: {e}")
            continue

    return best_rule, best_weights, min_error