"""gen_smodes.py

Input: data/{dataset}/train/modes.pl, data/{dataset}/model/lib.json
Output: data/{dataset}/model/smodes.pl
"""


import json, tempfile
from pathlib import Path 
import google.genai as genai

from utils import call_llm_unstructured, get_paths, RuleEvaluator

if __name__ == "__main__":
    import argparse, pprint

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_name")
    args = parser.parse_args()

    paths = get_paths(args.dataset_name)

    # Load config
    config = json.loads(paths["config"].read_text())
    target_predicate = config["target"]

    KEY = Path("key.txt").read_text().strip()
    TEMPLATE = (Path("prompts") / "summary.txt").read_text()

    # Load domain description
    desc = paths["desc"].read_text()

    modes_text = paths["modes"].read_text()

    aggregation_lib_text = paths["lib_json"].read_text()

    # Assemble prompt
    prompt = TEMPLATE.format(
        target=target_predicate,
        desc=desc,
        modes=modes_text,
        aggregation_lib=aggregation_lib_text
    )

    # Call Gemini
    client = genai.Client(api_key=KEY)
    result = call_llm_unstructured(prompt, client)
    
    
    # , delete=False
    with tempfile.NamedTemporaryFile(mode='w', suffix='.pl') as f:
        f.write(result)
        tempmodefile_path = Path(f.name)

        evaluator = RuleEvaluator(bk_path=paths["train_bk"])
        valid = evaluator.validate_modefile_syntax(tempmodefile_path)
        if not valid:
            print ("LLM output invalid. Retry")
            exit()
        
        print (result)
        paths["smodes"].write_text(result)
