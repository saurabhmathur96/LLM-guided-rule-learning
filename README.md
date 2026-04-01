# LLM-guided-rule-learning

## Setup
- Create a key.txt containing your gemini API key. 
- Install swi-prolog
- Install aleph on swi-prolog by executing `pack_install(aleph).` in `swipl`.
- Install python packages: numpy, scipy, scikit-learn, pandas, google-genai, pydantic, pyswip, srlearn
- If tox21 is not already setup, then install python package scikit-multilearn

## Learning for mutagenesis
1. If `data/mutagen/model` does not exist, run `bash setup_learning.sh`
2. Run `python learn.py mutagen`. This learns a single regressor boosting the current model and updates `data/mutagen/model/rules.json`
3. To evaluate the model against test data, run `python eval.py mutagen`