import google.genai as genai
from pathlib import Path 
import re, json, random, math
import numpy as np
from sklearn.metrics import roc_auc_score
from collections import Counter
from scipy.special import expit
from typing import List
from pydantic import BaseModel, Field, field_validator, model_validator, ValidationError

from srlearn.rdn import BoostedRDNRegressor
from srlearn import Background
from pathlib import Path
from srlearn.database import Database

EPSILON = 1e-5 # relative change in AUC-ROC must be greater than this value for a new rule to be kept


def summarize_bottom_clauses(pos_examples: dict, neg_examples: dict) -> str:
    def extract_features(body: list) -> set:
        features = set()
        for literal in body:
            pred = literal.split("(")[0]
            # args = literal.split("(")[1].rstrip(")").split(",")
            # a, b = args[0].strip(), args[1].strip()
            # keep A and B as-is, anonymize everything else
            # a = a if a in ("A", "B") else "_"
            # b = b if b in ("A", "B") else "_"
            # features.add(f"{pred}({a},{b})")
            features.add(pred)
        return features # features


    def get_feature_sets(examples: dict) -> list[set]:
        return [extract_features(ex["body"]) for ex in examples]
    
    def get_common_features(feature_sets: list[set], threshold: float = 0.5) -> set:
        counts = Counter()
        for fs in feature_sets:
            counts.update(fs)
        min_count = max(1, int(threshold * len(feature_sets)))
        return {f for f, c in counts.items() if c >= min_count}

    pos_features = get_feature_sets(pos_examples)
    neg_features = get_feature_sets(neg_examples)

    pos_common = get_common_features(pos_features)
    neg_common = get_common_features(neg_features)

    pos_only = sorted(pos_common - neg_common)
    neg_only = sorted(neg_common - pos_common)
    shared   = sorted(pos_common & neg_common)

    def to_rule(features, head="drug_sideeffect(A, B)"):
        if not features:
            return f"% (none)"
        body = ",\n    ".join(features)
        return f"{head} :-\n    {body}."

    lines = [
        "% Patterns common to POSITIVE examples only (most discriminative):",
        to_rule(pos_only),
        "\n% Patterns common to NEGATIVE examples only:",
        to_rule(neg_only),
        "\n% Patterns shared by both (least discriminative):",
        to_rule(shared),
    ]
    return "\n".join(lines)


def summarize_gradient_srlearn(queries: list, residuals: list, facts: list, modes: list):
    bk = Background(modes=modes, number_of_clauses=1)
    db = Database()
    db.facts = [f"{each}." for each in facts[17:]]
    db.pos = [f'regressionExample({query}, {residual}).' for query, residual in zip(queries, residuals)]
    
    bk.number_of_clauses = 1 # number of clauses to learn each iteration

    model = BoostedRDNRegressor(
        bk, target_predicate[:target_predicate.index('(')], n_estimators=5, node_size=4, max_tree_depth=1
    )
    model.fit(db)
    model.to_json("temp.srlearn.json")
    model_data = json.loads(Path("temp.srlearn.json").read_text())
    rule_texts = [each[each.index('\n\n\n')+3:].strip() for each in model_data[2]]
    result = []
    for rule_text in rule_texts:
        first, second =  rule_text.split('\n')
        head, body, *_ = (re.split(r'\s*:-\s*', first))

        pattern = r'[-+]?\d+\.\d+'
        match = re.search(pattern, head)
        assert match is not None
        w1 = float(match.group())
        
        pattern = r'[-+]?\d+\.\d+'
        match = re.search(pattern, second)
        assert match is not None
        w0 = float(match.group())
        
        body = body[body.index('*/')+2:]
        body = body.replace(', !).', '.')
        body = body.replace(')).', ').')
        body = body.rstrip('.')
        
        # print (f"{w0:.2f}", f"{w1:.2f}", body)
        result.append({
            "w0": round(w0, 2),
            "w1": round(w1, 2),
            "rule": f"{config['target']} :- {body}" 
        })

    return json.dumps(result, indent=2)

class PrologRule(BaseModel):
    """
    Represents a single Prolog Rule along with an explanation.
    """
    head: str = Field(..., description="The head of the rule")
    body: str = Field(..., description="The body of the rule")
    explanation: str

class KB(BaseModel):
    """
    A Knowledge Base containing a specific number of rules.
    """
    rules: List[PrologRule] = Field(
        ..., 
        min_length=5, 
        max_length=5, 
        description="Exactly 5 distinct rules."
    )


if __name__ == "__main__":
    import argparse, json, pprint
    from scipy.special import expit, softmax 
    from utils import RuleEvaluator, parse_facts, find_best_rule
    from sklearn.metrics import mean_squared_error


    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_name")

    args = parser.parse_args()
    base_path = Path("data") / args.dataset_name
    
    # read config
    config = json.loads((base_path / "config.json").read_text())
    target_predicate = config["target"]
    sample_size = config["sample_size"]

    KEY = Path("key.txt").read_text()
    TEMPLATE = Path("prompt_template.txt").read_text()

    # load bottom clauses
    model_path = base_path / "model"
    pos_bc_path = model_path / "pos_bc.json"
    neg_bc_path = model_path / "neg_bc.json"
    pos_bc, neg_bc = json.loads(pos_bc_path.read_text()), json.loads(neg_bc_path.read_text())

    target_labels = np.concatenate([np.ones(len(pos_bc)), np.zeros(len(neg_bc))])
    bc = pos_bc + neg_bc

    # load rules
    rules_path = model_path / "rules.json"
    if not rules_path.exists():
        rules = []
        existing_rules_text = ""
    
    else:
        rules = json.loads(rules_path.read_text())
        text_prefix = "\n### EXISTING RULES\n"
        existing_rules_text = text_prefix + json.dumps([{"rule": each["rule"], "explanation": each["explanation"]}
                                            for each in rules], indent=2) + '\n'
    
    lib_json_path = model_path / "lib.json"
    
    if not lib_json_path.exists():
        library_text = ""
        lib_pl_path = None
    else:
        library_text = "\n### RULE LIBRARY\n" + lib_json_path.read_text()
        lib_pl_path = model_path / "lib.pl"
        assert lib_pl_path.exists()
        

    # load facts
    facts = parse_facts((base_path / "train" / "bk.pl").read_text())
    evaluator = RuleEvaluator(facts, library_path=lib_pl_path)
        
    # compute regression output by evaluating rules
    current_reg = np.zeros(len(bc))
    examples = [each["example"] for each in bc]
    for each in rules:
        current_reg += evaluator.apply_weighted_rule(each["rule"], each["w0"], each["w1"], examples)
    
    # compute residual
    prev_prob = expit(current_reg)
    prev_auc = roc_auc_score(target_labels, prev_prob)
    residual = target_labels - prev_prob
    
    pos_sample = np.random.choice(bc, size=sample_size // 2, replace=False, p=softmax(residual))
    neg_sample = np.random.choice(bc, size=sample_size // 2, replace=False, p=softmax(-residual))

    # examples_text = summarize_bottom_clauses(pos_sample, neg_sample)
    # print (examples_text)

    from baseline_srlearn import capitalize_args
    modes_path = base_path / "train" / "modes.pl"
    pattern = r':- mode[bh]\([^,]+,\s*(.+?)\)\.'
    modes = [f"{capitalize_args(each)}." for each in re.findall(pattern, modes_path.read_text())]
    
    gradient_text = summarize_gradient_srlearn(examples, residual, facts, modes)
    print (gradient_text)


    # assemble prompt
    desc = (base_path / "desc.txt").read_text()
    prompt = TEMPLATE.format(
        target = target_predicate,
        existing_rules=existing_rules_text,
        library=library_text,
        desc=desc,
        gradient=gradient_text,
        # gradient=gradient_text,
        pos=json.dumps(pos_sample.tolist(), indent=2),
        neg=json.dumps(neg_sample.tolist(), indent=2)
    )

    try:
        candidates = []
        client = genai.Client(api_key = KEY)
        response = client.models.generate_content(
            model="gemini-2.5-flash", 
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": KB.model_json_schema() 
            }
        )
        kb = KB.model_validate_json(response.text)
        candidates += [
            {
                "rule": f"{each.head} :- {each.body}",
                "explanation": each.explanation
            }
            for each in kb.rules
        ]
        for each in candidates:
            print (each["rule"])
        best_rule, best_weights, min_error = find_best_rule(candidates, evaluator, examples, target_labels, prev_prob=prev_prob)
        if best_rule is None:
            print ("No rules learned. Retry.")
            exit()
        best_rule["w0"], best_rule["w1"] = best_weights
        current_reg += evaluator.apply_weighted_rule(best_rule["rule"], best_rule["w0"], best_rule["w1"], examples) 
        current_auc = roc_auc_score(target_labels, expit(current_reg))
        print (prev_auc, current_auc)
        relative_change = (current_auc - prev_auc)/prev_auc
        if relative_change < EPSILON:
            print (f"Relative change < {EPSILON}. No rules learned. Retry.")
            exit()

        
        pprint.pprint(best_rule)
        rules.append(best_rule)
        rules_path.write_text(json.dumps(rules,indent=2))
 
        
    except Exception as e:
        print(f"Validation Error: {e}")

