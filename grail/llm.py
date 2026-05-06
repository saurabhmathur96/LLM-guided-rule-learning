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
from typing import Any, Dict, List, Optional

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

def _parse_key_file(key_file: str) -> Dict[str, str]:
    """
    Parse an API key file.  Supports two formats:

    1. **Multi-key** (recommended) — one ``KEY=VALUE`` per line::

           GEMINI_API_KEY=AIza...
           OPENAI_API_KEY=sk-...

       Blank lines and ``#``-comments are ignored.

    2. **Legacy single-key** — the entire file is one bare key::

           AIza...

       Stored under the key ``"_bare"``.

    Returns:
        Dict mapping normalised names to key strings.
    """
    path = Path(key_file)
    if not path.exists():
        raise FileNotFoundError(
            f"API key file not found: '{key_file}'. "
            "Create it with lines like:\n"
            "  GEMINI_API_KEY=AIza...\n"
            "  OPENAI_API_KEY=sk-..."
        )

    keys: Dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            name, _, value = line.partition("=")
            keys[name.strip().upper()] = value.strip()
        else:
            # Legacy format: bare key on a single line
            keys["_bare"] = line

    if not keys:
        raise ValueError(f"API key file '{key_file}' is empty.")
    return keys


def _normalize_provider(provider: str) -> str:
    """Map user-facing provider aliases to canonical names."""
    p = provider.lower().strip()
    if p in ("claude", "anthropic"):
        return "anthropic"
    if p in ("gpt", "openai"):
        return "openai"
    if p in ("gemini", "google"):
        return "gemini"
    return p


def _load_api_key(key_file: str, provider: str = "") -> str:
    """
    Load the API key for *provider* from a (possibly multi-key) file.

    Resolution order:
      1. ``GEMINI_API_KEY`` / ``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY``.
      2. ``_bare`` — legacy single-key format (any provider).
    """
    keys = _parse_key_file(key_file)

    canonical = _normalize_provider(provider)
    # Primary lookup: canonical provider name
    env_name = f"{canonical.upper()}_API_KEY"
    if env_name in keys:
        return keys[env_name]

    # Accept CLAUDE_API_KEY as an alias for ANTHROPIC_API_KEY
    if canonical == "anthropic" and "CLAUDE_API_KEY" in keys:
        return keys["CLAUDE_API_KEY"]

    if "_bare" in keys:
        return keys["_bare"]

    available = ", ".join(k for k in keys if k != "_bare")
    raise KeyError(
        f"No API key found for provider '{provider}' in '{key_file}'. "
        f"Available keys: {available}. "
        f"Add a line like: {env_name}=your-key-here"
    )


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

    def __init__(self, config, prompt_log_dir: Optional[Path] = None):
        self.config = config
        self._template = Path(config.prompt_template_file).read_text()
        self._backend = None   # lazy-initialised on first call
        self._last_call_time: float = 0.0  # monotonic timestamp of last API call
        self._prompt_log_dir = Path(prompt_log_dir) if prompt_log_dir else None

    def _write_prompt_log(
        self,
        prompt: str,
        label: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._prompt_log_dir is None:
            return
        safe_label = "".join(c if (c.isalnum() or c in "-_") else "_" for c in label)
        ts = int(time.time() * 1000)
        path = self._prompt_log_dir / f"{safe_label}_{ts}.txt"
        self._prompt_log_dir.mkdir(parents=True, exist_ok=True)
        header = {
            "label": label,
            "timestamp_ms": ts,
            "provider": self.config.provider,
            "model": self.config.model,
            "temperature": getattr(self.config, "temperature", None),
            "prompt_chars": len(prompt),
        }
        if meta:
            header.update(meta)
        header_lines = "\n".join(f"# {k}: {v}" for k, v in header.items())
        path.write_text(f"{header_lines}\n\n{prompt}")

    # ------------------------------------------------------------------
    # Backend initialisation
    # ------------------------------------------------------------------

    def _get_backend(self):
        if self._backend is not None:
            return self._backend
        provider = _normalize_provider(self.config.provider)
        api_key = _load_api_key(self.config.api_key_file, provider)
        if provider == "gemini":
            import google.genai as genai
            self._backend = genai.Client(api_key=api_key)
        elif provider == "openai":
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
        elif provider == "anthropic":
            import anthropic
            self._backend = anthropic.Anthropic(api_key=api_key)
        else:
            raise ValueError(
                f"Unknown LLM provider: '{self.config.provider}'. "
                "Supported: 'gemini', 'openai', 'anthropic' (alias: 'claude')."
            )
        return self._backend

    # ------------------------------------------------------------------
    # Rate-limit pacing
    # ------------------------------------------------------------------

    def _pace(self):
        """Sleep if needed to respect request_delay between API calls."""
        delay = getattr(self.config, "request_delay", 0.0)
        if delay > 0:
            elapsed = time.monotonic() - self._last_call_time
            if elapsed < delay:
                wait = delay - elapsed
                logger.debug(f"Rate-limit pacing: sleeping {wait:.1f}s")
                time.sleep(wait)
        self._last_call_time = time.monotonic()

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
        self._pace()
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
        self._pace()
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

    def _call_anthropic(self, prompt: str, n_candidates: int) -> List[Dict]:
        """
        Use Claude via the Messages API with a forced tool call to get
        structured output. The tool's input_schema *is* the RuleSet schema,
        so Claude must return a parseable RuleSet as the tool arguments.
        """
        self._pace()
        client = self._get_backend()

        tool_schema = {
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

        response = client.messages.create(
            model=self.config.model,
            max_tokens=4096,
            temperature=self.config.temperature,
            tools=[{
                "name": "submit_rules",
                "description": (
                    "Submit the candidate first-order rules you propose "
                    "for the target predicate."
                ),
                "input_schema": tool_schema,
            }],
            tool_choice={"type": "tool", "name": "submit_rules"},
            messages=[{"role": "user", "content": prompt}],
        )

        # Extract the tool_use block from the response
        tool_block = None
        for block in response.content:
            if getattr(block, "type", None) == "tool_use":
                tool_block = block
                break
        if tool_block is None:
            raise ValueError(
                f"Anthropic response had no tool_use block: {response.content}"
            )

        rs = RuleSet.model_validate(tool_block.input)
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
        prompt_label: Optional[str] = None,
        prompt_meta: Optional[Dict[str, Any]] = None,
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

        provider = _normalize_provider(self.config.provider)
        for attempt in range(1, max_retries + 1):
            try:
                label = prompt_label or "llm_call"
                attempt_meta = {
                    "attempt": attempt,
                    "target": target,
                    "n_candidates": n_candidates,
                }
                if prompt_meta:
                    attempt_meta.update(prompt_meta)
                self._write_prompt_log(
                    prompt,
                    f"{label}_attempt{attempt}",
                    attempt_meta,
                )
                if provider == "gemini":
                    candidates = self._call_gemini(prompt, n_candidates)
                elif provider == "openai":
                    candidates = self._call_openai(prompt, n_candidates)
                elif provider == "anthropic":
                    candidates = self._call_anthropic(prompt, n_candidates)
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

    def generate_text(
        self,
        prompt: str,
        max_tokens: int = 1200,
        prompt_label: Optional[str] = None,
        prompt_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Prompt the LLM for unstructured text (no tool/schema).
        """
        label = prompt_label or "llm_text"
        self._write_prompt_log(prompt, label, prompt_meta)
        provider = _normalize_provider(self.config.provider)
        self._pace()
        client = self._get_backend()

        if provider == "gemini":
            response = client.models.generate_content(
                model=self.config.model,
                contents=prompt,
                config={"max_output_tokens": max_tokens},
            )
            return response.text
        if provider == "openai":
            response = client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.config.temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        if provider == "anthropic":
            response = client.messages.create(
                model=self.config.model,
                max_tokens=max_tokens,
                temperature=self.config.temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            parts = []
            for block in response.content:
                if getattr(block, "type", None) == "text":
                    parts.append(block.text)
            return "\n".join(parts)

        raise ValueError(
            f"Unknown LLM provider: '{self.config.provider}'. "
            "Supported: 'gemini', 'openai', 'anthropic' (alias: 'claude')."
        )
