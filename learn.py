#!/usr/bin/env python3
import argparse
import json
import pprint
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax
from sklearn.metrics import roc_auc_score
from pydantic import BaseModel, Field
from typing import List
import google.genai as genai

from utils import (
    RuleEvaluator, parse_facts, find_best_rule, get_paths,
    load_bottom_clauses, load_rules, save_rules, compute_regression,
    call_llm_structured
)

EPSILON = 1e-5

# 
## Pydantic schema

class PrologRule(BaseModel):
    rule: str
    explanation: str

class KB(BaseModel):
    rules: List[PrologRule] = Field(..., min_length=5, max_length=5)



# 
## Sampling

def sample_examples(bc: list, residual: np.ndarray, sample_size: int) -> tuple[list, list]:
    half = sample_size // 2
    pos_sample = np.random.choice(bc, size=half, replace=False, p=softmax(residual)).tolist()
    neg_sample = np.random.choice(bc, size=half, replace=False, p=softmax(-residual)).tolist()
    return pos_sample, neg_sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_name")
    args = parser.parse_args()

    paths = get_paths(args.dataset_name)
    config = json.loads(paths["config"].read_text())
    template = (Path("prompts") / "rule_gen.txt").read_text()
    client = genai.Client(api_key=Path("key.txt").read_text().strip())

    bc, labels = load_bottom_clauses(paths)
    target = config["target"]
    p = labels.mean()
    initial_rule  = { "rule": f"{target}", "w0": 0, "w1": np.log(p / (1 - p)), "explanation":  f"Base rate: {p:.1%} of training examples are {target}. All other rules correct from this prior."}
    rules = load_rules(paths, initial_rule=initial_rule)
    examples = [e["example"] for e in bc]

    facts = parse_facts(paths["train_bk"].read_text().strip())
    
    evaluator = RuleEvaluator(facts, library_path=paths["lib_pl"])
    
    current_reg = compute_regression(rules, evaluator, examples)
    prev_prob = expit(current_reg)
    prev_auc = roc_auc_score(labels, prev_prob)
    residual = labels - prev_prob

    pos_sample, neg_sample = sample_examples(bc, residual, config["sample_size"])
    
    # Assemble prompt
    existing_rules_text = ""
    if rules:
        existing_rules_text = "\n### EXISTING RULES\n" + json.dumps(
            [{"rule": r["rule"], "explanation": r["explanation"], "w0": f"{r['w0']:.2f}", "w1": f"{r['w1']:.2f}"} for r in rules], indent=2
        ) + "\n"
        print (existing_rules_text)

    library_text = "\n### RULE LIBRARY\n" + paths["lib_json"].read_text()

    prompt = template.format(
        target=config["target"],
        desc=paths["desc"].read_text(),
        existing_rules=existing_rules_text,
        library=library_text,
        pos=json.dumps(pos_sample, indent=2),
        neg=json.dumps(neg_sample, indent=2),
    )

    kb = KB.model_validate_json(
        call_llm_structured(prompt, KB.model_json_schema(), client)
    )
    candidates = [
        {"rule": f"{r.rule}", "explanation": r.explanation}
        for r in kb.rules
    ]
    for c in candidates:
        print(c["rule"])

    best_rule, best_weights, _ = find_best_rule(candidates, evaluator, examples, labels, prev_prob=prev_prob)
    if best_rule is None:
        print("No improving rule found.")
        exit()

    best_rule["w0"], best_rule["w1"] = best_weights
    current_reg += evaluator.apply_weighted_rule(best_rule["rule"], best_rule["w0"], best_rule["w1"], examples)
    current_auc = roc_auc_score(labels, expit(current_reg))
    relative_change = (current_auc - prev_auc) / prev_auc
    print(f"AUC: {prev_auc:.4f} → {current_auc:.4f} (Δ={relative_change:.4f})")

    if relative_change < EPSILON:
        print(f"Relative change < {EPSILON}. Rule rejected.")
        exit()

    pprint.pprint(best_rule)
    rules.append(best_rule)
    save_rules(paths, rules)

