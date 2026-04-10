"""
LLM interface for candidate rule generation.

Supports Gemini and OpenAI backends. The LLM is treated as an approximate
weak-learner oracle: it receives high-residual examples (as bottom clauses)
and proposes candidate first-order rules that should reduce the current
model's error. The symbolic filter (Prolog evaluation) discards hallucinated
or structurally invalid proposals.

Retry logic uses exponential back-off to handle transient API failures.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic schemas for structured LLM output
# ---------------------------------------------------------------------------

class PrologRule(BaseModel):
    head: str = Field(..., description="Head of the rule, e.g. 'active(A)'")
    body: str = Field(..., description="Body literals, comma-separated, e.g. 'nitro(A,X), ind1(A,1.0)'")
    explanation: str = Field(..., description="One-sentence description of the structural pattern")


class RuleSet(BaseModel):
    rules: List[PrologRule]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_api_key(key_file: str) -> str:
    path = Path(key_file)
    if not path.exists():
        raise FileNotFoundError(
            f"API key file not found: '{key_file}'. "
            "Create it with your provider's API key as the sole contents."
        )
    return path.read_text().strip()


def _format_existing_rules(rules: List[Dict]) -> str:
    """Renders already-learned rules for inclusion in the prompt."""
    if not rules:
        return ""
    lines = "\n".join(
        f"  - {r['rule']}  # {r.get('explanation', '')}" for r in rules
    )
    return (
        "\n### ALREADY LEARNED RULES\n"
        "Do NOT propose rules that are identical to, or subsumed by, any of these:\n"
        f"{lines}\n"
    )


# ---------------------------------------------------------------------------
# LLMClient
# ---------------------------------------------------------------------------

class LLMClient:
    """
    Unified LLM interface supporting Gemini and OpenAI backends.

    Usage:
        client = LLMClient(config.llm)
        candidates = client.generate_rules(
            target="active(A)",
            pos_bcs=[...],
            neg_bcs=[...],
            existing_rules=[...],
            domain_desc="...",
            n_candidates=5,
        )
    """

    def __init__(self, config):
        self.config = config
        self._template = Path(config.prompt_template_file).read_text()
        self._backend = None   # lazy-initialised on first call

    # ------------------------------------------------------------------
    # Backend initialisation
    # ------------------------------------------------------------------

    def _get_backend(self):
        if self._backend is not None:
            return self._backend
        api_key = _load_api_key(self.config.api_key_file)
        if self.config.provider == "gemini":
            import google.genai as genai
            self._backend = genai.Client(api_key=api_key)
        elif self.config.provider == "openai":
            import openai
            try:
                self._backend = openai.OpenAI(api_key=api_key)
            except TypeError:
                # openai SDK < 1.55 passes 'proxies' to httpx, but
                # httpx >= 0.28 removed that kwarg. Work around by
                # supplying an explicit http_client.
                import httpx
                self._backend = openai.OpenAI(
                    api_key=api_key,
                    http_client=httpx.Client(),
                )
        else:
            raise ValueError(
                f"Unknown LLM provider: '{self.config.provider}'. "
                "Supported: 'gemini', 'openai'."
            )
        return self._backend

    # ------------------------------------------------------------------
    # Provider-specific calls
    # ------------------------------------------------------------------

    def _call_gemini(self, prompt: str, n_candidates: int) -> List[Dict]:
        schema = {
            "type": "object",
            "required": ["rules"],
            "properties": {
                "rules": {
                    "type": "array",
                    "minItems": n_candidates,
                    "maxItems": n_candidates,
                    "items": {
                        "type": "object",
                        "required": ["head", "body", "explanation"],
                        "properties": {
                            "head":        {"type": "string"},
                            "body":        {"type": "string"},
                            "explanation": {"type": "string"},
                        },
                    },
                }
            },
        }
        client = self._get_backend()
        response = client.models.generate_content(
            model=self.config.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_json_schema": schema,
            },
        )
        rs = RuleSet.model_validate_json(response.text)
        return [
            {"rule": f"{r.head} :- {r.body}", "explanation": r.explanation}
            for r in rs.rules
        ]

    def _call_openai(self, prompt: str, n_candidates: int) -> List[Dict]:
        client = self._get_backend()
        response = client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=self.config.temperature,
        )
        data = json.loads(response.choices[0].message.content)
        rs = RuleSet.model_validate(data)
        return [
            {"rule": f"{r.head} :- {r.body}", "explanation": r.explanation}
            for r in rs.rules
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_rules(
        self,
        target: str,
        pos_bcs: List[Dict],
        neg_bcs: List[Dict],
        existing_rules: List[Dict],
        domain_desc: str,
        n_candidates: int,
        max_retries: Optional[int] = None,
        library_text: str = "",
    ) -> List[Dict]:
        """
        Prompt the LLM to generate n_candidates candidate Prolog rules.

        Args:
            target:         Target predicate string, e.g. "active(A)".
            pos_bcs:        Bottom clauses of high-residual positive examples.
            neg_bcs:        Bottom clauses of high-residual negative examples.
            existing_rules: Already-learned rules (to suppress duplicates).
            domain_desc:    Natural-language domain description.
            n_candidates:   Number of rules to request.
            max_retries:    API retry attempts (default: config.max_retries is
                            not used here; pass explicitly or use 3).
            library_text:   Formatted auxiliary predicate library text to
                            include in the prompt (empty string to omit).

        Returns:
            List of dicts with keys "rule" (Prolog string) and "explanation".
            Empty list if all retries fail.
        """
        if max_retries is None:
            max_retries = 3

        prompt = self._template.format(
            target=target,
            n_candidates=n_candidates,
            existing_rules=_format_existing_rules(existing_rules),
            library=library_text,
            desc=domain_desc,
            pos="\n".join(",".join(bc["body"]) for bc in pos_bcs),
            neg="\n".join(",".join(bc["body"]) for bc in neg_bcs),
        )

        for attempt in range(1, max_retries + 1):
            try:
                if self.config.provider == "gemini":
                    candidates = self._call_gemini(prompt, n_candidates)
                elif self.config.provider == "openai":
                    candidates = self._call_openai(prompt, n_candidates)
                else:
                    raise ValueError(f"Unknown provider: {self.config.provider}")

                logger.debug(f"LLM returned {len(candidates)} candidates")
                return candidates

            except Exception as exc:
                wait = 2 ** attempt
                logger.warning(
                    f"LLM call failed (attempt {attempt}/{max_retries}): {exc}. "
                    f"Retrying in {wait}s…"
                )
                if attempt < max_retries:
                    time.sleep(wait)

        logger.error("All LLM retries exhausted. Returning empty candidate list.")
        return []
