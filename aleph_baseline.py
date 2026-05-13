from gen_bc import *
from utils import RuleEvaluator, compute_optimal_leaf_values as compute_optimal_weights, parse_facts
import numpy as np

import json
def learn_rules(background_modes, background, positives, negatives) -> list[dict]:
    kb = build_kb(background_modes, positives, negatives)
    eval = RuleEvaluator(background)
    pos, neg = parse_facts(positives), parse_facts(negatives)
    examples = pos+neg
    target = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    prolog = Prolog()
    
    # Use a temp file for the combined KB
    with tempfile.NamedTemporaryFile(mode='w', suffix='.pl', delete=False) as f:
        f.write(kb)
        kb_path = f.name

    try:
        # Load the KB into Prolog
        prolog.consult(kb_path.replace('\\', '/'))

        # Run induce/0 and capture show(theory)
        # show(theory) displays all rules learned during induction
        query = "induce, with_output_to(string(S), show(theory))"
        
        rules = []
        for sol in prolog.query(query, maxresult=10):
            raw = sol['S']
            theory_text = raw.decode() if isinstance(raw, bytes) else raw
            # print (repr(theory_text))
            # Split theory into individual rules (separated by .)
            # We filter out empty strings and Aleph metadata in brackets
            rules = [r.strip() for r in re.split(r'\n\n',theory_text) if r.strip()]
            
            for rule in rules:
                if rule.startswith('[theory]'): # Skip [theory] header
                    continue
                if not '\n' in rule:
                    continue
                if not rule.startswith('[Rule'): 
                    continue
                parsed = rule[rule.index('\n')+1:].replace('\n', '').replace('\t', '')
                
               
                rules.append(parsed)
                if len(rules) > 10:
                    break
        
        results = []
        for each in rules:
            pred_mask = np.array(eval.apply_rule(each, examples)).astype(int)        
            w0, w1 = compute_optimal_weights(target, pred_mask)
            results.append({ "rule": each, "w0": w0, "w1": w1})

        return results
    finally:
        if os.path.exists(kb_path):
            os.unlink(kb_path)

if __name__ == '__main__':
    import argparse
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
    bkmodes_path = model_path / "bkmodes.pl"
    op_path = model_path / "aleph_rules.json"

    background_modes = bkmodes_path.read_text()
    background = parse_facts(bk_path.read_text())
    positives = pos_path.read_text()
    negatives = neg_path.read_text()

    rules = learn_rules(background_modes, background, positives, negatives)

    with open(op_path, 'w') as f:
        json.dump(rules, f, indent=2)
    