"""
Input: data/{dataset}/train/bk.pl, data/{dataset}/train/modes.pl
Output: data/{dataset}/model/lib.pl, data/{dataset}/model/lib.json
"""

import google.genai as genai
from pathlib import Path
import json
from pydantic import BaseModel, Field
from typing import List
from utils import get_paths, call_llm_structured, RuleEvaluator



class AuxiliaryPredicate(BaseModel):
    predicate: str = Field(..., description="Full Prolog predicate definition")
    signature: str = Field(..., description="functor/arity e.g. num_common_coauthors/3")
    output_arguments: str = Field(..., description="Description of each argument position")
    explanation: str = Field(..., description="What relational pattern this captures")

class AuxiliaryPredicateList(BaseModel):
    auxiliary_predicates: List[AuxiliaryPredicate] = Field(
        ...,
        min_length=5,
        max_length=10,
        description="Between 5 and 10 auxiliary predicate definitions."
    )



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
    TEMPLATE = (Path("prompts") / "lib.txt").read_text()

    # Load domain description
    desc = paths["desc"].read_text()

    modes_text = paths["modes"].read_text()

    # Assemble prompt
    prompt = TEMPLATE.format(
        target=target_predicate,
        desc=desc,
        modes=modes_text
    )

    # Call Gemini
    client = genai.Client(api_key=KEY)
    try:
        schema = AuxiliaryPredicateList.model_json_schema()
        response_text = call_llm_structured(prompt, schema, client)
        result = AuxiliaryPredicateList.model_validate_json(response_text)
        candidates = [p.model_dump() for p in result.auxiliary_predicates]

        print(f"Generated {len(candidates)} auxiliary predicates → {paths['lib_json']}")
        pprint.pprint(candidates)

        evaluator = RuleEvaluator(bk_path=paths["train_bk"])
        valid_output = evaluator.validate_and_filter_predicates(candidates)

        if not valid_output:
            print("No valid predicates generated. Retry.")
            exit()
        
        print(f"{len(valid_output)}/{len(candidates)} predicates passed syntax check.")
        
        paths["lib_json"].write_text(json.dumps(valid_output, indent=2))

        paths["lib_pl"].write_text('\n'.join([
            each["predicate"]
            for each in valid_output
        ]))

    except Exception as e:
        print(f"Error: {e}")
        raise