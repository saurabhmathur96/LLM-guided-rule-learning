"""
Configuration dataclasses for GRAIL experiments.

Configs are loaded from YAML files and validated at startup.
All path fields are relative to the project root (working directory).

Example:
    config = ExperimentConfig.from_yaml("configs/mutagen.yaml")
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class DataConfig:
    """Paths and metadata for a single dataset."""
    name: str
    target: str           # e.g. "active(A)"
    train_dir: str
    test_dir: str
    desc_file: str        # Natural-language domain description for the LLM
    model_dir: str        # Where bottom clauses and learned rules are stored

    @property
    def train_path(self) -> Path:
        return Path(self.train_dir)

    @property
    def test_path(self) -> Path:
        return Path(self.test_dir)

    @property
    def model_path(self) -> Path:
        return Path(self.model_dir)


@dataclass
class BoostingConfig:
    """Hyperparameters for the gradient boosting loop."""
    # Core boosting
    learning_rate: float = 0.1      # Shrinkage applied to each rule's leaf weights
    max_iterations: int = 10        # Maximum number of boosting rounds

    # LLM interaction
    n_candidates: int = 5           # Candidate rules requested per LLM call
    sample_size: int = 10           # Total examples shown to LLM (split evenly +/-)
    max_retries: int = 3            # Re-prompt attempts when no valid rule is found

    # Initialization
    init_log_odds: bool = True      # F_0 = log(n_pos/n_neg); False → F_0 = 0

    # Rule selection
    allow_duplicates: bool = False  # Block rules with identical coverage masks

    # Sampling strategy (ablation axis)
    sampling_strategy: str = "residual"  # "residual" | "uniform"


@dataclass
class LLMConfig:
    """LLM backend settings."""
    provider: str = "gemini"                        # "gemini" | "openai" | "anthropic" (alias: "claude")
    model: str = "gemini-2.5-flash"
    temperature: float = 0.7
    api_key_file: str = "key.txt"
    prompt_template_file: str = "prompt_template.txt"
    library_prompt_template_file: str = "lib_prompt_template.txt"
    request_delay: float = 0.0                      # Seconds to wait between API calls (rate-limit pacing)


@dataclass
class ExperimentConfig:
    """Top-level config: combines data, boosting, and LLM settings."""
    data: DataConfig
    boosting: BoostingConfig = field(default_factory=BoostingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    seed: int = 42
    output_dir: str = "results"
    eval_every: int = 1             # Evaluate test metrics every N iterations

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        """Load and validate a config from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)

        data = DataConfig(**raw["data"])
        boosting = BoostingConfig(**raw.get("boosting", {}))
        llm = LLMConfig(**raw.get("llm", {}))
        exp = raw.get("experiment", {})

        return cls(
            data=data,
            boosting=boosting,
            llm=llm,
            seed=exp.get("seed", 42),
            output_dir=exp.get("output_dir", "results"),
            eval_every=exp.get("eval_every", 1),
        )

    def to_yaml(self, path: str | Path):
        """Serialize config back to YAML (useful for logging experiment settings)."""
        d = {
            "data": dataclasses.asdict(self.data),
            "boosting": dataclasses.asdict(self.boosting),
            "llm": dataclasses.asdict(self.llm),
            "experiment": {
                "seed": self.seed,
                "output_dir": self.output_dir,
                "eval_every": self.eval_every,
            },
        }
        with open(path, "w") as f:
            yaml.dump(d, f, default_flow_style=False, sort_keys=False)
