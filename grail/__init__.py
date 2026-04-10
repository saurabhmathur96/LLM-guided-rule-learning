"""
GRAIL: Gradient-boosted Rule Induction with LLM-guided hypothesis generation.

A neuro-symbolic rule learning framework that uses an LLM as an approximate
weak-learner oracle within functional gradient boosting over first-order logic.
"""

from .config import ExperimentConfig, DataConfig, BoostingConfig, LLMConfig
from .evaluator import RuleEvaluator, parse_facts
from .metrics import compute_metrics

__all__ = [
    "ExperimentConfig",
    "DataConfig",
    "BoostingConfig",
    "LLMConfig",
    "RuleEvaluator",
    "parse_facts",
    "compute_metrics",
]


def __getattr__(name: str):
    """Lazy import of heavy classes to avoid requiring LLM/Prolog deps at import time."""
    if name == "GRAIL":
        from .boosting import GRAIL
        return GRAIL
    if name in ("generate_library", "validate_predicates", "load_library",
                "save_library", "format_library_for_prompt"):
        from . import library
        return getattr(library, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
