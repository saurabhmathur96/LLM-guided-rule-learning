# LLM-guided-rule-learning

`learn.py` is the main learning script. It implements one iteration of gradient boosting. To do so, it prompts an LLM (Gemini) to generate 5 rules using a random sample of examples with high errors (represented as bottom clauses). Each rule is used to construct a decision stump, and weights for its left and right leaves are learned. Finally, the decision stump with the least error is selected and added to the model.

`eval.py` is the main evaluation script. It reads the gradient boosted model in `data/<dataset>/model/rules.json` and evaluates it against the test data in `data/<dataset>/test.` It summarizes the results at each iteration using AUC-ROC, AUC-PR, and the negative conditional log-likelihood (log-loss).

`gen_bc.py` is an auxiliary script that precomputes the bottom clauses corresponding to all training examples. It is invoked by `setup_learning.sh`

`utils.py` contains functions and classes used for i/o, rule evaluation, and weight learning 

## Setup

- Create a `key.txt` containing your Gemini API key. 
- Install `swi-prolog`
- Install aleph on swi-prolog by executing `pack_install(aleph).` in `swipl`.
- Install python packages: `numpy, scipy, scikit-learn, pandas, google-genai, pydantic, pyswip, srlearn`
- If tox21 is not already setup, then install the python package `scikit-multilearn`
- Ensure that the dataset directory has the following structure
```
data
└── <dataset>
    ├── config.json
    ├── desc.txt
    ├── test
    │   ├── bk.pl
    │   ├── modes.pl
    │   ├── neg.pl
    │   └── pos.pl
    └── train
        ├── bk.pl
        ├── modes.pl
        ├── neg.pl
        └── pos.pl
```

## Example: mutagenesis
1. If `data/mutagen/model` does not exist, run `bash setup_learning.sh`
2. Run `python learn.py mutagen`. This learns a single regressor boosting the current model and updates `data/mutagen/model/rules.json`
3. To evaluate the model against test data, run `python eval.py mutagen`
