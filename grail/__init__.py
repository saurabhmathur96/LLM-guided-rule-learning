"""
GRAIL: Gradient-boosted Rule Induction with LLM-guided hypothesis generation.

A neuro-symbolic rule learning framework that uses an LLM as an approximate
weak-learner oracle within functional gradient boosting over first-order logic.
"""

from .config import ExperimentConfig, DataConfig, BoostingConfig, LLMConfig
from .boosting import GRAIL
from .evaluator import RuleEvaluator, parse_facts
from .metrics import compute_metrics

__all__ = [
    "ExperimentConfig",
    "DataConfig",
    "BoostingConfig",
    "LLMConfig",
    "GRAIL",
    "RuleEvaluator",
    "parse_facts",
    "compute_metrics",
]
