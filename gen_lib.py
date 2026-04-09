import google.genai as genai
from pathlib import Path
import json
from pydantic import BaseModel, Field
from typing import List
from pyswip import Prolog
from pyswip.prolog import PrologError

def make_prolog_with_bk(bk_path: Path) -> Prolog:
    """
    Load background knowledge into a Prolog instance so that
    existence_errors from undefined base predicates don't mask syntax errors.
    """
    prolog = Prolog()
    prolog.consult(str(bk_path))
    return prolog


def check_prolog_syntax(predicate_str: str, prolog: Prolog) -> tuple[bool, str]:
    try:
        prolog.assertz(predicate_str.rstrip('.'))
        return True, ""
    except PrologError as e:
        return False, str(e)
    except Exception as e:
        return False, f"Unexpected error: {e}"


def validate_all_predicates(predicates: list[dict], bk_path: Path) -> list[dict]:
    prolog = make_prolog_with_bk(bk_path)
    valid = []
    for p in predicates:
        ok, err = check_prolog_syntax(p["predicate"], prolog)
        if ok:
            valid.append(p)
        else:
            print(f"Dropping {p['signature']}: {err}")
    return valid

class AuxiliaryPredicate(BaseModel):
    predicate: str = Field(..., description="Full Prolog predicate definition")
    signature: str = Field(..., description="functor/arity e.g. num_common_coauthors/3")
    output_arguments: str = Field(..., description="Description of each argument position")
    feature_type: str = Field(..., description="one of: cardinality | set_overlap | existence | extreme_value | path")
    grounding_query: str = Field(..., description="Prolog query to generate all ground facts")
    explanation: str = Field(..., description="What relational pattern this captures")

class AuxiliaryPredicateList(BaseModel):
    auxiliary_predicates: List[AuxiliaryPredicate] = Field(
        ...,
        min_length=3,
        max_length=10,
        description="Between 3 and 10 auxiliary predicate definitions."
    )



if __name__ == "__main__":
    import argparse, pprint

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_name")
    parser.add_argument(
        "--output_json", 
        default="lib.json",
        help="Full output filename within the model directory"
    )
    parser.add_argument(
        "--output_pl", 
        default="lib.pl",
        help="Output prolog library filename within the model directory"
    )
    args = parser.parse_args()

    base_path = Path("data") / args.dataset_name
    bk_path = base_path / "train" / "bk.pl"

    output_json_path = base_path / "model" / args.output_json
    output_pl_path = base_path / "model" / args.output_pl

    # Load config
    config = json.loads((base_path / "config.json").read_text())
    target_predicate = config["target"]

    KEY = Path("key.txt").read_text().strip()
    TEMPLATE = Path("lib_prompt_template.txt").read_text()

    # Load domain description
    desc = (base_path / "desc.txt").read_text()


    # Assemble prompt
    prompt = TEMPLATE.format(
        target=target_predicate,
        desc=desc,
    )

    # Call Gemini
    client = genai.Client(api_key=KEY)
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": AuxiliaryPredicateList.model_json_schema()
            }
        )

        result = AuxiliaryPredicateList.model_validate_json(response.text)
        output = [p.model_dump() for p in result.auxiliary_predicates]

        valid_output = validate_all_predicates(output, bk_path)

        if not valid_output:
            print("No valid predicates generated. Retry.")
            exit()

        print(f"{len(valid_output)}/{len(output)} predicates passed syntax check.")
        output_json_path.write_text(json.dumps(valid_output, indent=2))

        print(f"Generated {len(output)} auxiliary predicates → {output_json_path}")
        pprint.pprint(output)

        output_pl_path.write_text('\n'.join([
            each["predicate"]
            for each in valid_output
        ]))

    except Exception as e:
        print(f"Error: {e}")
        raise