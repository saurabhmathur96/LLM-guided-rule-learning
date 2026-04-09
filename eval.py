import argparse, json
from pathlib import Path

import numpy as np
from scipy.special import expit 
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

from utils import RuleEvaluator, parse_facts



parser = argparse.ArgumentParser()
parser.add_argument("dataset_name")
parser.add_argument("--model_name", default="rules")

args = parser.parse_args()
base_path = Path("data") / args.dataset_name

# load data
model_path = base_path / "model"
pos_path = base_path / "test" / "pos.pl"
neg_path = base_path / "test" / "neg.pl"
bk_path = base_path / "test" / "bk.pl"
pos, neg, bk = [parse_facts(each.read_text()) for each in [pos_path, neg_path, bk_path]]

target_labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
examples = pos + neg

# load rules
rules_path = model_path / f"{args.model_name}.json"# "rules.json"
rules = json.loads(rules_path.read_text())

lib_pl_path = model_path / "lib.pl"
if not (args.model_name == "rules" and lib_pl_path.exists()):
    lib_pl_path = None
# Instantiate evaluator
evaluator = RuleEvaluator(bk, examples=examples, library_path=lib_pl_path)

# compute regression output by evaluating rules
current_reg = np.zeros(len(examples))
for i, each in enumerate(rules):
    current_reg += evaluator.apply_weighted_rule(each["rule"], each["w0"], each["w1"], examples)
    p = expit(current_reg)
    auc_roc = roc_auc_score(target_labels, p)
    apr = average_precision_score(target_labels, p)
    ll = log_loss(target_labels, p)
    print (f"[Iteration {i+1}] AUC-ROC = {auc_roc:.2f}, AUC-PR = {apr:.2f}, log_loss = {ll:.2f}")
    print ("-"*70)


# Baselines
# ---------
# ILP - aleph
# Directly prompt LLM to output prob for an example and relevant background facts
# 1 shot rule generation
# BoostSRL
