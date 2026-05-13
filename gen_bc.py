#!/usr/bin/env python3
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional
from pyswip import Prolog


# ---------------------------------------------------------------------------
# Build a single .pl file the Aleph SWI pack understands
# ---------------------------------------------------------------------------

ALEPH_HEADER = """\
:- use_module(library(aleph)).
:- aleph.
:- aleph_set(verbose, 0).
"""

def build_kb(background: str, positives: str, negatives: str) -> str:
    """
    Wrap the three file contents in the begin/end directives that the
    Aleph SWI-Prolog pack expects in a single-file KB.
    """
    return (
        ALEPH_HEADER
        + background.strip() + "\n\n"
        + ":- begin_in_pos.\n"
        + positives.strip() + "\n"
        + ":- end_in_pos.\n\n"
        + ":- begin_in_neg.\n"
        + negatives.strip() + "\n"
        + ":- end_in_neg.\n"
    )


# ---------------------------------------------------------------------------
# Parse positive examples from the .f file text
# ---------------------------------------------------------------------------

def parse_positive_examples(positives: str) -> List[str]:
    """
    Extract Prolog facts from the positive examples file.
    Returns them in source order; index 0 == Aleph example 1.
    """
    return [
        fact.strip().rstrip('.')
        for fact in re.findall(r'[^\n%][^\n]*\.', positives)
    ]


# ---------------------------------------------------------------------------
# Saturate an example and capture the bottom clause text
# ---------------------------------------------------------------------------

def capture_bottom_clause(prolog: Prolog, idx: int) -> Optional[str]:
    """
    Call sat(N) to build the bottom clause for the Nth positive example,
    capturing what show(bottom) prints via with_output_to(string(S), ...).
    Returns the text as a str, or None if sat/1 fails.
    """
    query = f"sat({idx}), with_output_to(string(S), show(bottom))"
    for sol in prolog.query(query):
        raw = sol['S']
        return raw.decode() if isinstance(raw, bytes) else raw
    return None


# ---------------------------------------------------------------------------
# Parse Aleph's show(bottom) output into head + body literals
# ---------------------------------------------------------------------------

def parse_bottom_clause(text: str) -> dict:
    """
    Parse the text produced by show(bottom) into:
      { 'head': str, 'body': [str, ...], 'raw': str }

    Aleph prints:
      [bottom clause]
      grandparent(A,B) :-
         parent(A,C),
         parent(C,B).
      [literals] [3]
      [saturation time] [...]
    """
    clause_lines = [
        line.strip() for line in text.strip().splitlines()
        if not (line.strip().startswith('[') and line.strip().endswith(']'))
    ]
    clause_text = ' '.join(clause_lines).rstrip('.')

    if ':-' in clause_text:
        head_part, body_part = clause_text.split(':-', 1)
        return {
            'head': head_part.strip(),
            'body': _split_top_level(body_part.strip()),
            'raw':  text,
        }
    return {'head': clause_text.strip(), 'body': [], 'raw': text}


def _split_top_level(s: str) -> List[str]:
    """Split a Prolog conjunction on commas not inside parentheses."""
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


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def get_bottom_clauses(background, positives, negatives, max_clauses=1000) -> List[Dict]:
    
    examples = parse_positive_examples(positives)
    # print(f"Positive examples ({len(examples)}): {examples}\n")

    kb = build_kb(background, positives, negatives)

    prolog = Prolog()
    with tempfile.NamedTemporaryFile(mode='w', suffix='.pl', delete=False) as f:
        f.write(kb)
        kb_path = f.name

    try:
        prolog.consult(kb_path.replace('\\', '/'))

        results = []
        for idx, term in enumerate(examples, start=1):
            raw = capture_bottom_clause(prolog, idx)
            if raw is None:
                results.append({'index': idx, 'example': term,
                                 'error': f'sat({idx}) failed'})
                continue
            parsed = parse_bottom_clause(raw)
            parsed['index']   = idx
            parsed['example'] = term
            results.append(parsed)
            if len(results) > max_clauses:
                break

        return results
    finally:
        os.unlink(kb_path)





if __name__ == '__main__':
    if len(sys.argv) != 5:
        print(f"Usage: python {sys.argv[0]} <background> <pos> <neg> <output>")
        print(f"  e.g. python {sys.argv[0]} family.b family.f family.n family.json")
        print(f"  Expects family.b, family.f, family.n in the current directory.")
        sys.exit(1)
    
   
    bg_path, pos_path, neg_path, op_path = [Path(each) for each in sys.argv[1:]]

    for p in (bg_path, pos_path, neg_path):
        if not p.exists():
            raise FileNotFoundError(f"Expected file not found: {p}")


    background, positives, negatives = bg_path.read_text(), pos_path.read_text(), neg_path.read_text()
    keys = ["example", "head", "body"]
    import json, random
    with open(op_path, 'w') as f:
        
        json.dump([
            {key: each[key] for key in keys}
            for each in get_bottom_clauses(background, positives, negatives)
        ], f, indent=2)
    # print_results(get_bottom_clauses(background, negatives, positives))