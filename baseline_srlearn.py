import numpy as np
import pandas as pd
from srlearn.rdn import BoostedRDNRegressor
from srlearn import Background
from pathlib import Path
from srlearn.database import Database
import argparse, json, pprint
from scipy.special import expit, softmax 
from utils import RuleEvaluator, parse_facts, find_best_rule
from sklearn.metrics import mean_squared_error

import re 

def capitalize_args(mode):
    # Match the predicate name and its arguments
    match = re.match(r'(\w+)\((.+)\)', mode)
    if not match:
        return mode
    
    predicate = match.group(1)
    args = match.group(2)
    
    # Capitalize each argument (preserve +, -, # prefix)
    def cap_arg(arg):
        arg = arg.strip()
        if arg[0] in ('+', '-', '#'):
            return arg[0] + arg[1].upper() + arg[2:]
        return arg[0].upper() + arg[1:]
    
    capitalized_args = ', '.join(cap_arg(a) for a in args.split(','))
    return f"{predicate}({capitalized_args})"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_name")

    args = parser.parse_args()
    base_path = Path("data") / args.dataset_name

    # read config
    config = json.loads((base_path / "config.json").read_text())
    target_predicate = config["target"]

    # load bottom clauses
    model_path = base_path / "model"
    pos_path = base_path / "train" / "pos.pl"
    neg_path = base_path / "train" / "neg.pl"
    bk_path = base_path / "train" / "bk.pl"

    pos, neg, facts = [parse_facts(each.read_text()) for each in [pos_path, neg_path, bk_path]]
    modes_path = base_path / "train" / "modes.pl"

    pattern = r':- mode[bh]\([^,]+,\s*(.+?)\)\.'
    modes = [f"{capitalize_args(each)}." for each in re.findall(pattern, modes_path.read_text())]
    print (modes)

    bk = Background(modes=modes, number_of_clauses=1)
    db = Database()
    db.facts = [f"{each}." for each in facts[17:]]
    db.pos = [f'regressionExample({pred}, 1).' for pred in pos[:10000]]
    db.pos += [f'regressionExample({pred}, 0).' for pred in neg[:10000]]
    bk.number_of_clauses = 1 # number of clauses to learn each iteration

    model = BoostedRDNRegressor(
        bk, target_predicate[:target_predicate.index('(')], n_estimators=20, node_size=4, max_tree_depth=1
    )
    model.fit(db)

    model.to_json(model_path / "srlearn.json")
    model_data = json.loads((model_path / "srlearn.json").read_text())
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
        # body = body.replace(').', '.')
        print (f"{w0:.2f}", f"{w1:.2f}", body)
        result.append({
            "w0": w0,
            "w1": w1,
            "rule": f"{config['target']} :- {body}" 
        })
        
        print ('-'*80)
    (model_path / "srlearn.json").write_text(json.dumps(result))