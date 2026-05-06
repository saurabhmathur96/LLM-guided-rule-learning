"""
Auxiliary predicate (library) generation for GRAIL.

This module implements a two-stage pipeline:

1. **Generation**: An LLM proposes auxiliary Prolog predicates that precompute
   useful relational features (cardinality, set overlap, existence, path-based)
   over the background knowledge.

2. **Validation**: Each predicate is checked for:
   - Prolog syntax correctness (via assertz into a BK-loaded engine)
   - Runtime correctness (grounding query executes without error within a timeout)

The validated library is saved as:
- ``lib.json``: Structured metadata (signature, explanation, feature type, etc.)
- ``lib.pl``: Raw Prolog definitions, ready for ``consult/1`` by the evaluator.

During training, the evaluator ``consult``s ``lib.pl`` so that learned rules can
reference library predicates.  The LLM prompt also receives the library
signatures and explanations so it knows what aggregates are available.
"""

from __future__ import annotations

import json
import logging
import signal
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from pyswip import Prolog
from pyswip.prolog import PrologError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class AuxiliaryPredicate(BaseModel):
    """Schema for a single LLM-generated auxiliary predicate."""
    predicate: str = Field(..., description="Full Prolog predicate definition")
    signature: str = Field(..., description="functor/arity, e.g. num_common_coauthors/3")
    output_arguments: str = Field(..., description="Description of each argument position")
    feature_type: str = Field(..., description="One of: cardinality | set_overlap | existence | extreme_value | path")
    grounding_query: str = Field(..., description="Prolog query to generate all ground facts")
    explanation: str = Field(..., description="What relational pattern this captures")


class AuxiliaryPredicateList(BaseModel):
    """Top-level schema for the LLM response."""
    auxiliary_predicates: List[AuxiliaryPredicate] = Field(
        ...,
        min_length=3,
        max_length=10,
        description="Between 3 and 10 auxiliary predicate definitions.",
    )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

class _TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _TimeoutError("Prolog query timed out")


def _make_prolog_with_bk(bk_path: Path) -> Prolog:
    """Create a Prolog engine pre-loaded with background knowledge."""
    prolog = Prolog()
    prolog.consult(str(bk_path))
    return prolog


def check_syntax(predicate_str: str, prolog: Prolog) -> Tuple[bool, str]:
    """
    Check that a predicate definition is syntactically valid Prolog.

    Uses ``assertz`` into an engine that already has BK loaded, so that
    undefined-predicate errors for BK predicates are avoided.

    Returns:
        (ok, error_message)
    """
    try:
        prolog.assertz(predicate_str.rstrip("."))
        return True, ""
    except PrologError as e:
        return False, str(e)
    except Exception as e:
        return False, f"Unexpected error: {e}"


def check_runtime(
    predicate_str: str,
    grounding_query: str,
    prolog: Prolog,
    timeout_seconds: int = 10,
) -> Tuple[bool, str]:
    """
    Check that a predicate actually executes at runtime.

    Asserts the predicate, runs the grounding query (with a timeout),
    and retracts the predicate afterward.  This catches issues that
    ``assertz`` alone cannot: wrong arities, references to undefined
    predicates in the body, non-termination, etc.

    Returns:
        (ok, error_message)
    """
    clause = predicate_str.rstrip(".")
    try:
        prolog.assertz(clause)
    except Exception as e:
        return False, f"assertz failed: {e}"

    query = grounding_query.rstrip(".").rstrip()
    ok, err = True, ""

    # Use SIGALRM for timeout on Unix; skip timeout on other platforms
    use_alarm = hasattr(signal, "SIGALRM")
    old_handler = None
    try:
        if use_alarm:
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(timeout_seconds)
        # Execute grounding query — we only need to confirm it produces
        # at least one result without error, so limit to 5 results.
        results = list(prolog.query(query, maxresult=5))
        logger.debug(f"  grounding query returned {len(results)} result(s)")
    except _TimeoutError:
        ok, err = False, f"Grounding query timed out after {timeout_seconds}s"
    except PrologError as e:
        ok, err = False, f"Runtime error: {e}"
    except Exception as e:
        ok, err = False, f"Unexpected runtime error: {e}"
    finally:
        if use_alarm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
        try:
            prolog.retract(clause)
        except Exception:
            pass

    return ok, err


def validate_predicates(
    predicates: List[Dict],
    bk_path: Path,
    runtime_check: bool = True,
    timeout_seconds: int = 10,
) -> List[Dict]:
    """
    Validate a list of auxiliary predicates against background knowledge.

    Two-phase validation:
    1. Syntax check via ``assertz`` (fast, always on).
    2. Runtime check via grounding query execution (optional, catches deeper bugs).

    Predicates are validated in order so that later predicates can reference
    earlier ones (the Prolog engine accumulates definitions).

    Args:
        predicates:       List of predicate dicts (from LLM output).
        bk_path:          Path to the background knowledge file (``bk.pl``).
        runtime_check:    Whether to execute grounding queries for runtime validation.
        timeout_seconds:  Per-predicate timeout for grounding query execution.

    Returns:
        List of predicates that passed all checks.
    """
    prolog = _make_prolog_with_bk(bk_path)
    valid = []

    for p in predicates:
        sig = p.get("signature", "<unknown>")

        # Phase 1: syntax
        ok, err = check_syntax(p["predicate"], prolog)
        if not ok:
            logger.warning(f"Dropping {sig}: syntax error — {err}")
            continue

        # Phase 2: runtime (optional)
        if runtime_check and p.get("grounding_query"):
            ok, err = check_runtime(
                p["predicate"], p["grounding_query"], prolog, timeout_seconds
            )
            if not ok:
                logger.warning(f"Dropping {sig}: runtime error — {err}")
                continue

        valid.append(p)
        logger.info(f"Validated: {sig}")

    return valid


# ---------------------------------------------------------------------------
# Library I/O
# ---------------------------------------------------------------------------

def save_library(predicates: List[Dict], json_path: Path, pl_path: Path):
    """
    Save validated predicates as JSON metadata and a Prolog file.

    The ``.pl`` file contains only the predicate definitions (one per line),
    suitable for ``consult/1`` by the evaluator.
    """
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(predicates, indent=2))

    pl_lines = []
    for p in predicates:
        defn = p["predicate"].strip()
        # Ensure each definition ends with a period
        if not defn.endswith("."):
            defn += "."
        pl_lines.append(defn)
    pl_path.write_text("\n".join(pl_lines) + "\n")

    logger.info(f"Library saved: {json_path} ({len(predicates)} predicates)")
    logger.info(f"Prolog file:  {pl_path}")


def load_library(json_path: Path) -> Optional[List[Dict]]:
    """Load library metadata from JSON. Returns None if file doesn't exist."""
    if not json_path.exists():
        return None
    return json.loads(json_path.read_text())


def format_library_for_prompt(predicates: List[Dict]) -> str:
    """
    Format library predicates for inclusion in the rule-learning LLM prompt.

    Only includes signature, predicate definition, and explanation — omits
    grounding_query, output_arguments, and feature_type to save prompt tokens.
    """
    if not predicates:
        return ""
    lines = []
    for p in predicates:
        lines.append(f"% {p['signature']} — {p['explanation']}")
        lines.append(p["predicate"].strip())
        lines.append("")
    body = "\n".join(lines)
    return (
        "\n### AUXILIARY PREDICATE LIBRARY\n"
        "The following auxiliary predicates are available in the background knowledge.\n"
        "You MAY use them in rule bodies:\n\n"
        f"{body}"
    )


# ---------------------------------------------------------------------------
# Generation entry point
# ---------------------------------------------------------------------------

def generate_library(
    bk_path: Path,
    desc: str,
    target: str,
    prompt_template: str,
    llm_config,
    runtime_check: bool = True,
    timeout_seconds: int = 10,
    prompt_log_dir: Optional[Path] = None,
) -> List[Dict]:
    """
    Generate and validate auxiliary predicates using an LLM.

    Args:
        bk_path:            Path to background knowledge (bk.pl).
        desc:               Natural-language domain description.
        target:             Target predicate string (e.g. "active(A)").
        prompt_template:    The library prompt template string (with {target}, {desc}).
        llm_config:         LLMConfig dataclass with provider/model/key settings.
        runtime_check:      Whether to run grounding queries for validation.
        timeout_seconds:    Timeout per grounding query.

    Returns:
        List of validated predicate dicts.
    """
    prompt = prompt_template.format(target=target, desc=desc)
    if prompt_log_dir:
        prompt_log_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time() * 1000)
        path = prompt_log_dir / f"library_prompt_{ts}.txt"
        header = "\n".join([
            f"# timestamp_ms: {ts}",
            f"# provider: {llm_config.provider}",
            f"# model: {llm_config.model}",
            f"# temperature: {llm_config.temperature}",
            f"# prompt_chars: {len(prompt)}",
        ])
        path.write_text(f"{header}\n\n{prompt}")

    # --- Call LLM ---
    from .llm import _load_api_key, _normalize_provider
    provider = _normalize_provider(llm_config.provider)
    api_key = _load_api_key(llm_config.api_key_file, provider)

    if provider == "gemini":
        import google.genai as genai
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=llm_config.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": AuxiliaryPredicateList.model_json_schema(),
            },
        )
        result = AuxiliaryPredicateList.model_validate_json(response.text)

    elif provider == "openai":
        import openai
        try:
            client = openai.OpenAI(api_key=api_key)
        except TypeError:
            # openai SDK < 1.55 passes 'proxies' to httpx, but
            # httpx >= 0.28 removed that kwarg. Work around by
            # supplying an explicit http_client.
            import httpx
            client = openai.OpenAI(api_key=api_key, http_client=httpx.Client())
        response = client.chat.completions.create(
            model=llm_config.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=llm_config.temperature,
        )
        result = AuxiliaryPredicateList.model_validate_json(
            response.choices[0].message.content
        )

    elif provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        # Use forced tool use for structured output
        tool_schema = AuxiliaryPredicateList.model_json_schema()
        # Strip Pydantic-specific $defs — Anthropic expects a plain JSON schema
        tool_schema.pop("$defs", None)
        response = client.messages.create(
            model=llm_config.model,
            max_tokens=8192,
            temperature=llm_config.temperature,
            tools=[{
                "name": "submit_auxiliary_predicates",
                "description": (
                    "Submit the auxiliary Prolog predicate definitions you "
                    "propose for enriching the hypothesis space."
                ),
                "input_schema": tool_schema,
            }],
            tool_choice={"type": "tool", "name": "submit_auxiliary_predicates"},
            messages=[{"role": "user", "content": prompt}],
        )
        tool_block = None
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                tool_block = block
                break
        if tool_block is None:
            raise ValueError(
                f"Anthropic response had no tool_use block: {response.content}"
            )
        result = AuxiliaryPredicateList.model_validate(tool_block.input)
    else:
        raise ValueError(
            f"Unknown LLM provider: {llm_config.provider}. "
            "Supported: 'gemini', 'openai', 'anthropic' (alias: 'claude')."
        )

    raw = [p.model_dump() for p in result.auxiliary_predicates]
    logger.info(f"LLM proposed {len(raw)} auxiliary predicates")

    # --- Validate ---
    valid = validate_predicates(
        raw, bk_path,
        runtime_check=runtime_check,
        timeout_seconds=timeout_seconds,
    )
    logger.info(f"{len(valid)}/{len(raw)} predicates passed validation")

    return valid
