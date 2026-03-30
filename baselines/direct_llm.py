"""
Direct LLM baseline.

For each example, extracts its relevant facts from the background knowledge
and asks the LLM directly for a probability estimate. No rules are learned;
no Prolog evaluation occurs. This tests the LLM's raw predictive power
without any symbolic scaffold.

The prompt is deliberately minimal — only the facts about the specific
compound are shown, plus a one-sentence task description. This is a fair
upper bound on "what the LLM knows by itself."

Paper role: establishes whether iterative rule learning (GRAIL) adds value
over simply querying a pretrained LLM. Expected to underperform GRAIL on
structured relational data due to calibration issues and inability to reason
over long conjunction chains.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_compound_id(example: str) -> Optional[str]:
    """
    Extract compound identifier from a Prolog query string.

    e.g. 'active(d64)'  →  'd64'
         'active(d64).' →  'd64'
    """
    m = re.search(r'\((\w+)\)', example.rstrip("."))
    return m.group(1) if m else None


def _relevant_facts(all_facts: List[str], compound_id: str) -> List[str]:
    """
    Filter background knowledge facts that mention the given compound.

    Keeps only ground facts (no ':-') that contain the compound ID as a token,
    to avoid matching substrings (e.g. 'd1' inside 'd10').
    """
    pattern = re.compile(r'\b' + re.escape(compound_id) + r'\b')
    return [f for f in all_facts if ':-' not in f and pattern.search(f)]


# ---------------------------------------------------------------------------
# Structured output schema
# ---------------------------------------------------------------------------

class _Prediction(BaseModel):
    probability: float = Field(..., ge=0.0, le=1.0,
                               description="P(positive class) in [0, 1]")
    reasoning: str = Field("", description="Brief justification (optional)")


_PROMPT_TEMPLATE = """\
### ROLE
You are an expert in {domain_name}. Your task is to estimate the probability
that the following compound belongs to the positive class.

### TARGET
{target_description}

### COMPOUND FACTS
{facts}

### OUTPUT
Respond with a JSON object:
{{
  "probability": <float between 0.0 and 1.0>,
  "reasoning": "<one sentence>"
}}
"""


# ---------------------------------------------------------------------------
# DirectLLMBaseline
# ---------------------------------------------------------------------------

class DirectLLMBaseline:
    """
    LLM as a direct probabilistic classifier over relational background facts.

    For each query example, constructs a prompt containing only that example's
    relevant BK facts, and requests a probability from the LLM. One API call
    per example — no batching (maintains interpretability of per-example cost).

    Args:
        llm_config:  LLMConfig from ExperimentConfig.
        domain_name: Short domain label for the prompt, e.g. "chemistry".
        target_description: Natural-language description of the positive class,
                            e.g. "the compound is mutagenic".
    """

    def __init__(self, llm_config, domain_name: str, target_description: str):
        self.config = llm_config
        self.domain_name = domain_name
        self.target_description = target_description
        self._backend = None

    def _get_backend(self):
        if self._backend is not None:
            return self._backend
        key = Path(self.config.api_key_file).read_text().strip()
        if self.config.provider == "gemini":
            import google.genai as genai
            self._backend = genai.Client(api_key=key)
        elif self.config.provider == "openai":
            import openai
            self._backend = openai.OpenAI(api_key=key)
        else:
            raise ValueError(f"Unknown provider: {self.config.provider}")
        return self._backend

    def _call(self, prompt: str, max_retries: int = 3) -> Optional[float]:
        """Call LLM and parse a probability from the response."""
        schema = {
            "type": "object",
            "required": ["probability"],
            "properties": {
                "probability": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "reasoning":   {"type": "string"},
            },
        }
        for attempt in range(1, max_retries + 1):
            try:
                if self.config.provider == "gemini":
                    client = self._get_backend()
                    resp = client.models.generate_content(
                        model=self.config.model,
                        contents=prompt,
                        config={
                            "response_mime_type": "application/json",
                            "response_json_schema": schema,
                        },
                    )
                    pred = _Prediction.model_validate_json(resp.text)
                elif self.config.provider == "openai":
                    client = self._get_backend()
                    resp = client.chat.completions.create(
                        model=self.config.model,
                        messages=[{"role": "user", "content": prompt}],
                        response_format={"type": "json_object"},
                        temperature=self.config.temperature,
                    )
                    pred = _Prediction.model_validate_json(
                        resp.choices[0].message.content
                    )
                return pred.probability

            except Exception as exc:
                wait = 2 ** attempt
                logger.warning(
                    f"LLM call failed (attempt {attempt}/{max_retries}): {exc}. "
                    f"Retrying in {wait}s…"
                )
                if attempt < max_retries:
                    time.sleep(wait)

        logger.error("All retries failed for this example. Returning 0.5.")
        return 0.5

    def predict_proba(
        self,
        examples: List[str],
        bk_facts: List[str],
        max_retries: int = 3,
    ) -> np.ndarray:
        """
        Estimate P(positive) for each example.

        Args:
            examples:   List of Prolog query strings, e.g. ['active(d64)', ...].
            bk_facts:   All background knowledge facts for this split.
            max_retries: Per-example retry budget.

        Returns:
            np.ndarray of shape (len(examples),) with probabilities in [0, 1].
        """
        probabilities = []
        for i, ex in enumerate(examples):
            compound_id = _extract_compound_id(ex)
            if compound_id is None:
                logger.warning(f"Could not extract compound ID from: {ex!r}. Using 0.5.")
                probabilities.append(0.5)
                continue

            facts = _relevant_facts(bk_facts, compound_id)
            if not facts:
                logger.warning(f"No relevant facts found for {compound_id}. Using 0.5.")
                probabilities.append(0.5)
                continue

            prompt = _PROMPT_TEMPLATE.format(
                domain_name=self.domain_name,
                target_description=self.target_description,
                facts="\n".join(f"  {f}." for f in facts),
            )

            prob = self._call(prompt, max_retries=max_retries)
            probabilities.append(prob)
            logger.debug(f"[{i+1}/{len(examples)}] {compound_id}: p={prob:.4f}")

        return np.array(probabilities)
