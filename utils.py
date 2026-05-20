import re, json
from pathlib import Path
import numpy as np
from pyswip import Prolog
from pyswip.prolog import PrologError
from sklearn.metrics import mean_squared_error

from typing import List, Tuple


def get_paths(dataset_name):
    base = Path("data") / dataset_name
    return {
        "base": base,

        "modes": base / "train" / "modes.pl",
        "config": base / "config.json",
        "desc": base / "desc.txt",

        "train_pos": base / "train" / "pos.pl",
        "train_neg": base / "train" / "neg.pl",
        "train_bk": base / "train" / "bk.pl",
        
        "test_pos": base / "test" / "pos.pl",
        "test_neg": base / "test" / "neg.pl",
        "test_bk": base / "test" / "bk.pl",

        "model": base / "model",
        "lib_json": base / "model" / "lib.json",
        "lib_pl": base / "model" / "lib.pl",
        "smodes": base / "model" / "smodes.pl",
        "pos_bc": base / "model" / "pos_bc.json",
        "neg_bc": base / "model" / "neg_bc.json",
        "rules": base / "model" / "rules.json",
        
        
    }


def load_bottom_clauses(paths: dict) -> tuple[list, np.ndarray]:
    pos_bc = json.loads(paths["pos_bc"].read_text())
    neg_bc = json.loads(paths["neg_bc"].read_text())
    labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
    return pos_bc + neg_bc, labels

def load_rules(paths: dict, initial_rule: dict) -> list:
    if not paths["rules"].exists():
        return [initial_rule]
    print("Loading existing rules.")
    return json.loads(paths["rules"].read_text())

def save_rules(paths: dict, rules: list):
    paths["rules"].write_text(json.dumps(rules, indent=2))

def call_llm_unstructured(prompt, client):
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    return response.text

def call_llm_structured(prompt, schema, client):
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={"response_mime_type": "application/json",
                "response_json_schema": schema}
    )
    return response.text

def parse_facts(text: str) -> List[str]:
    """Extract Prolog facts from raw text."""
    return [
        fact.strip().rstrip('.')
        for fact in text.splitlines() # re.findall(r'[^\n%][^\n]*\.', text)
        if fact.strip() and not fact.startswith('%')
    ]

class RuleEvaluator:
    def __init__(self, facts: List[str] = [], library_path: Path = None, bk_path: Path = None):
        self.prolog = Prolog()
        if bk_path is not None:
            self.prolog.consult(str(bk_path))
        if library_path is not None:
            self.prolog.consult(str(library_path))
        self.facts = facts
        for fact in facts:
            self.prolog.assertz(fact.rstrip('.'))

    def apply_rule(self, rule_string: str, queries: List[str]) -> np.ndarray:
        self.prolog.assertz(rule_string.rstrip('.'))
        predictions = [1 if list(self.prolog.query(q.rstrip('.'), maxresult=1)) else 0 for q in queries]
        self.prolog.retract(rule_string.rstrip('.'))
        return np.array(predictions, dtype=int)

    def apply_weighted_rule(self, rule_string: str, w0: float, w1: float, queries: List[str]) -> np.ndarray:
        binary_predictions = self.apply_rule(rule_string, queries)
        return (binary_predictions == 0) * w0 + (binary_predictions == 1) * w1

    def check_syntax(self, predicate_str: str) -> tuple[bool, str]:
        try:
            self.prolog.assertz(predicate_str.rstrip('.'))
            return True, ""
        except PrologError as e:
            return False, str(e)
        except Exception as e:
            return False, f"Unexpected error: {e}"

    def validate_and_filter_predicates(self, predicates: list[dict]) -> list[dict]:
        valid = []
        for p in predicates:
            ok, err = self.check_syntax(p["predicate"])
            if ok:
                valid.append(p)
            else:
                print(f"Dropping {p['signature']}: {err}")
        return valid
    
    def validate_modefile_syntax(self, modes_path: Path) -> tuple[bool, str]:
        try:
            self.prolog.consult(str(modes_path))
            return True, ""
        except PrologError as e:
            return False, str(e)
        except Exception as e:
            return False, f"Unexpected error: {e}"


def compute_regression(rules: list, evaluator: RuleEvaluator, examples: list) -> np.ndarray:
    reg = np.zeros(len(examples))
    for rule in rules:
        reg += evaluator.apply_weighted_rule(rule["rule"], rule["w0"], rule["w1"], examples)
    return reg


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
        except PrologError as pe:
            print(f"Skipping rule due to evaluation error: {pe}")
            continue
        except Exception as e:
            print(f"Skipping rule due to error: {e}")
            continue

    return best_rule, best_weights, min_error