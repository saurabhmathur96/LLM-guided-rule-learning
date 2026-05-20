import argparse, json, os, tempfile
from utils import get_paths, parse_facts
from pyswip import Prolog
from typing import Dict, List, Optional

ALEPH_HEADER = """\
:- use_module(library(aleph)).
:- aleph.
:- aleph_set(verbose, 0).
"""

def build_kb(background: str, modes: str, library: str, positives: str, negatives: str) -> str:
    return (
        ALEPH_HEADER
        + modes.strip() + "\n\n"
        + library.strip() + "\n\n"
        + background.strip() + "\n\n"
        + ":- begin_in_pos.\n"
        + positives.strip() + "\n"
        + ":- end_in_pos.\n\n"
        + ":- begin_in_neg.\n"
        + negatives.strip() + "\n"
        + ":- end_in_neg.\n"
    )


def parse_bottom_clause(text: str) -> dict:
    clause_lines = [
        line.strip() for line in text.strip().splitlines()
        if not (line.strip().startswith('[') and line.strip().endswith(']'))
    ]
    clause_text = ' '.join(clause_lines).rstrip('.')
    if ':-' in clause_text:
        head, body = clause_text.split(':-', 1)
        return {'head': head.strip(), 'body': _split_top_level(body.strip())}
    return {'head': clause_text.strip(), 'body': []}

def _split_top_level(s: str) -> List[str]:
    parts, depth, buf = [], 0, []
    for ch in s:
        if ch == '(':
            depth += 1; buf.append(ch)
        elif ch == ')':
            depth -= 1; buf.append(ch)
        elif ch == ',' and depth == 0:
            parts.append(''.join(buf).strip()); buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append(''.join(buf).strip())
    return [p for p in parts if p]

def capture_bottom_clause(prolog: Prolog, idx: int) -> Optional[str]:
    query = f"sat({idx}), with_output_to(string(S), show(bottom))"
    for sol in prolog.query(query):
        raw = sol['S']
        return raw.decode() if isinstance(raw, bytes) else raw
    return None

def get_bottom_clauses(
    background: str,
    modes: str,
    library: str,
    positives: str,
    negatives: str,
) -> List[Dict]:
    kb = build_kb(background, modes, library, positives, negatives)

    prolog = Prolog()
    with tempfile.NamedTemporaryFile(mode='w', suffix='.pl', delete=False) as f:
        f.write(kb)
        kb_path = f.name
    try:
        prolog.consult(kb_path.replace('\\', '/'))
        results = []
        
        for idx, example in enumerate(parse_facts(positives), start=1):
            raw = capture_bottom_clause(prolog, idx)
            print (raw)
            if raw is None:
                print(f"Warning: sat({idx}) failed for {example}")
                continue
            parsed = parse_bottom_clause(raw)
            parsed['example'] = example
            results.append(parsed)
        return results
    finally:
        os.unlink(kb_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_name")
    parser.add_argument("--reverse", default=False, action="store_true")
    args = parser.parse_args()

    paths = get_paths(args.dataset_name)
    background = paths["train_bk"].read_text()
    modes      = paths["smodes"].read_text()
    library    = paths["lib_pl"].read_text()
    positives  = paths["train_pos"].read_text()
    negatives  = paths["train_neg"].read_text()

    if not args.reverse:
        pos_results = get_bottom_clauses(background, modes, library, positives, negatives)
        paths["pos_bc"].write_text(json.dumps(pos_results, indent=2))
        print(f"Generated {len(pos_results)} positive bottom clauses.")
    else:
        neg_results = get_bottom_clauses(background, modes, library, negatives, positives)
        paths["neg_bc"].write_text(json.dumps(neg_results, indent=2))
        print(f"Generated {len(neg_results)} negative bottom clauses.")

    
    