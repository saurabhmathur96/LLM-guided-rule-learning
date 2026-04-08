import google.genai as genai
from pathlib import Path 
import json, random
import sys 
import numpy as np

from scipy.special import expit
from typing import List
from pydantic import BaseModel, Field, field_validator, model_validator, ValidationError

import json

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
        
    

    # load facts
    facts = parse_facts((base_path / "train" / "bk.pl").read_text())
    examples = [each["example"] for each in pos_bc + neg_bc]
    evaluator = RuleEvaluator(facts, examples=examples)
        
    # compute regression output by evaluating rules
    current_reg = np.zeros(len(bc))
    examples = [each["example"] for each in bc]
    for each in rules:
        current_reg += evaluator.apply_weighted_rule(each["rule"], each["w0"], each["w1"], examples)
    
    # compute residual
    prev_prob = expit(current_reg)
    residual = target_labels - prev_prob
    
    pos_sample = np.random.choice(bc, size=sample_size // 2, replace=False, p=softmax(residual))
    neg_sample = np.random.choice(bc, size=sample_size // 2, replace=False, p=softmax(-residual))

    # assemble prompt
    desc = (base_path / "desc.txt").read_text()
    prompt = TEMPLATE.format(
        target = target_predicate,
        existing_rules=existing_rules_text,
        desc=desc,
        pos=json.dumps(pos_sample.tolist(), indent=2), # '\n- '.join([','.join(each["body"]) for each in pos_sample]),
        neg=json.dumps(neg_sample.tolist(), indent=2) # '\n- '.join([','.join(each["body"]) for each in neg_sample])
    )

    client = genai.Client(api_key = KEY)
    response = client.models.generate_content(
        model="gemini-2.5-flash", 
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_json_schema": KB.model_json_schema() 
        }
    )

    try:
        kb = KB.model_validate_json(response.text)
        candidates = [
            {
                "rule": f"{each.head} :- {each.body}",
                "explanation": each.explanation
            }
            for each in kb.rules
        ]
        best_rule, best_weights, min_error = find_best_rule(candidates, evaluator, examples, target_labels)

        if best_rule is None:
            print("No valid rule found in this iteration, skipping.")
        else:
            best_rule["w0"], best_rule["w1"] = best_weights
            pprint.pprint(best_rule)
            rules.append(best_rule)
            rules_path.write_text(json.dumps(rules,indent=2))
        # with open("candidates.json", "w") as f:
        #     json.dump([{
        #         "rule": f"{rule.head} :- {rule.body}",
        #         "explanation": rule.explanation
        #     }
        #     for rule in kb.rules], f, indent = 2)
        
    except Exception as e:
        print(f"Validation Error: {e}")

