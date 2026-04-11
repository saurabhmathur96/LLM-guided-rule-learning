#!/usr/bin/env python3
"""
Run GRAIL experiments across multiple domains, baselines, and trials.

Executes a configurable experiment matrix and saves per-trial results into
a structured directory tree:

    results/{domain}/{method}/trial_{seed}/
        metrics.json          # Per-iteration test metrics
        rules.json            # Learned rules (if applicable)
        config_used.yaml      # Snapshot of config used

Usage:
    # Run all defaults (all domains, all baselines, 5 trials)
    python scripts/run_experiments.py

    # Specific domains and baselines
    python scripts/run_experiments.py --domains mutagen kinship --baselines aleph_ilp boostsrl

    # GRAIL only, 10 trials
    python scripts/run_experiments.py --baselines grail --trials 10

    # GRAIL with and without library (ablation)
    python scripts/run_experiments.py --baselines grail grail_no_lib --trials 5

    # Dry run — print what would be executed
    python scripts/run_experiments.py --dry-run
"""

import argparse
import itertools
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_experiments")

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

CONFIGS = {
    "mutagen":          "configs/mutagen.yaml",
    "carcinogenesis":   "configs/carcinogenesis.yaml",
    "kinship":          "configs/kinship.yaml",
    "imdb":             "configs/imdb.yaml",
    "uwcse":            "configs/uwcse.yaml",
    "nations_embassy":  "configs/nations_embassy.yaml",
    "umls_causes":      "configs/umls_causes.yaml",
}

# Methods and how to invoke them.
# "type" is one of: grail, grail_no_lib, baseline
# "baseline_name" is the --baseline arg to run_baseline.py (for type=baseline)
# "extra_args" are appended to the command line.
METHODS = {
    # GRAIL variants
    "grail": {
        "type": "grail",
        "description": "GRAIL (full: LLM + boosting + library)",
    },
    "grail_no_lib": {
        "type": "grail_no_lib",
        "description": "GRAIL without auxiliary predicate library",
    },
    # Traditional ILP
    "aleph_ilp": {
        "type": "baseline",
        "baseline_name": "aleph_ilp",
        "extra_args": [],
        "description": "Aleph-style sequential covering",
    },
    # Gradient boosting baselines
    "boostsrl": {
        "type": "baseline",
        "baseline_name": "boostsrl",
        "extra_args": [],
        "description": "BoostSRL: gradient boosting + beam search stumps",
    },
    "boosted_rrt": {
        "type": "baseline",
        "baseline_name": "boosted_rrt",
        "extra_args": [],
        "description": "Boosted Relational Regression Trees",
    },
    "boosted_rdn": {
        "type": "baseline",
        "baseline_name": "boosted_rdn",
        "extra_args": [],
        "description": "BoostedRDN via srlearn (Java)",
    },
    # Differentiable / neural baselines
    "alphailp": {
        "type": "baseline",
        "baseline_name": "alphailp",
        "extra_args": [],
        "description": "AlphaILP: differentiable ILP with soft attention",
    },
    "neurallp": {
        "type": "baseline",
        "baseline_name": "neurallp",
        "extra_args": [],
        "description": "NeuralLP: chain-of-relations scoring",
    },
    # Ablations
    "direct_llm": {
        "type": "baseline",
        "baseline_name": "direct_llm",
        "extra_args": [],
        "description": "Direct LLM: per-example LLM classification (no rules)",
    },
    "one_shot": {
        "type": "baseline",
        "baseline_name": "one_shot",
        "extra_args": [],
        "description": "One-shot LLM: single call → N rules + LR weights",
    },
    "random_boost": {
        "type": "baseline",
        "baseline_name": "random_boost",
        "extra_args": [],
        "description": "Random boosting: GRAIL loop with random literal sampling",
    },
}


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _trial_dir(base_output: str, domain: str, method: str, seed: int) -> Path:
    return Path(base_output) / domain / method / f"trial_{seed}"


def _build_grail_cmd(config_path: str, trial_out: Path, seed: int,
                     iterations: int, no_library: bool) -> list:
    """Build command list for running GRAIL training + evaluation."""
    cmd = [
        sys.executable, "scripts/train.py",
        "--config", config_path,
        "--iterations", str(iterations),
        "--eval",
        "--log-level", "INFO",
    ]
    if no_library:
        cmd.append("--no-library")
    return cmd


def _build_baseline_cmd(config_path: str, baseline_name: str,
                        iterations: int, extra_args: list) -> list:
    """Build command list for running a baseline."""
    cmd = [
        sys.executable, "scripts/run_baseline.py",
        "--config", config_path,
        "--baseline", baseline_name,
        "--log-level", "INFO",
    ]
    if iterations and baseline_name in ("random_boost", "uniform_boost",
                                         "boostsrl", "boosted_rrt"):
        cmd.extend(["--iterations", str(iterations)])
    cmd.extend(extra_args)
    return cmd


def _patch_config_seed(config_path: str, seed: int, output_dir: str) -> str:
    """
    Read a YAML config, override seed and output_dir, write to a temp file.
    Returns path to the patched config.
    """
    import yaml
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    raw.setdefault("experiment", {})["seed"] = seed
    raw["experiment"]["output_dir"] = output_dir

    patched_path = Path(output_dir) / "config_patched.yaml"
    patched_path.parent.mkdir(parents=True, exist_ok=True)
    with open(patched_path, "w") as f:
        yaml.dump(raw, f, default_flow_style=False, sort_keys=False)
    return str(patched_path)


def _run_cmd(cmd: list, label: str, timeout: int) -> dict:
    """Execute a command and return status dict."""
    logger.info(f"  [{label}] Running: {' '.join(cmd)}")
    start = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = time.time() - start
        success = result.returncode == 0
        if not success:
            logger.warning(f"  [{label}] FAILED (exit {result.returncode}) "
                           f"after {elapsed:.0f}s")
            logger.warning(f"  stderr: {result.stderr[-500:]}")
        else:
            logger.info(f"  [{label}] Completed in {elapsed:.0f}s")
        return {
            "success": success,
            "returncode": result.returncode,
            "elapsed_seconds": round(elapsed, 1),
            "stdout": result.stdout[-2000:] if result.stdout else "",
            "stderr": result.stderr[-2000:] if result.stderr else "",
        }
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        logger.error(f"  [{label}] TIMEOUT after {elapsed:.0f}s")
        return {
            "success": False,
            "returncode": -1,
            "elapsed_seconds": round(elapsed, 1),
            "stdout": "",
            "stderr": "TIMEOUT",
        }


def _collect_results(trial_out: Path, domain: str, method: str) -> dict:
    """Gather whatever result files were produced for this trial."""
    collected = {}

    # GRAIL: train_metrics.json is written to output_dir/domain/
    for candidate in [
        trial_out / domain / "train_metrics.json",
        trial_out / "train_metrics.json",
    ]:
        if candidate.exists():
            collected["metrics"] = json.loads(candidate.read_text())
            break

    # Baselines: {baseline}.json is written to output_dir/domain/
    method_info = METHODS.get(method, {})
    baseline_name = method_info.get("baseline_name", method)
    for candidate in [
        trial_out / domain / f"{baseline_name}.json",
        trial_out / f"{baseline_name}.json",
    ]:
        if candidate.exists():
            collected["metrics"] = json.loads(candidate.read_text())
            break

    # Rules files
    for candidate_pattern in [
        trial_out / domain / f"{baseline_name}_rules.json",
        trial_out / f"{baseline_name}_rules.json",
        trial_out / domain / "eval_test.json",
    ]:
        if candidate_pattern.exists():
            collected["rules_detail"] = json.loads(candidate_pattern.read_text())
            break

    # GRAIL rules checkpoint
    for candidate in [
        trial_out / domain / "rules.json",
    ]:
        if candidate.exists():
            collected["rules"] = json.loads(candidate.read_text())
            break

    return collected


def _clear_model_checkpoint(config_path: str):
    """Remove the model rules.json to avoid resumption contamination across trials."""
    import yaml
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    model_dir = raw.get("data", {}).get("model_dir")
    if model_dir:
        rules_file = Path(model_dir) / "rules.json"
        if rules_file.exists():
            rules_file.unlink()


def _model_dir_of(config_path: str) -> Path:
    """Extract data.model_dir from a YAML config."""
    import yaml
    with open(config_path) as f:
        raw = yaml.safe_load(f)
    return Path(raw["data"]["model_dir"])


def _run_setup(config_path: str, force: bool, timeout: int) -> bool:
    """Run scripts/setup_dataset.py against the unpatched config."""
    model_dir = _model_dir_of(config_path)
    pos_bc = model_dir / "pos_bc.json"
    neg_bc = model_dir / "neg_bc.json"
    if not force and pos_bc.exists() and neg_bc.exists():
        logger.info(f"  [setup] already present at {model_dir} — skipping")
        return True
    cmd = [
        sys.executable, "scripts/setup_dataset.py",
        "--config", config_path,
        "--log-level", "INFO",
    ]
    if force:
        cmd.append("--force")
    result = _run_cmd(cmd, f"setup:{model_dir.parent.name}", timeout)
    return result["success"]


def _run_library_gen(config_path: str, force: bool, timeout: int) -> bool:
    """Run scripts/generate_library.py against the unpatched config."""
    model_dir = _model_dir_of(config_path)
    lib_json = model_dir / "lib.json"
    lib_pl = model_dir / "lib.pl"
    if not force and lib_json.exists() and lib_pl.exists():
        logger.info(f"  [library] already present at {model_dir} — skipping")
        return True
    if force and lib_json.exists():
        lib_json.unlink()
    if force and lib_pl.exists():
        lib_pl.unlink()
    cmd = [
        sys.executable, "scripts/generate_library.py",
        "--config", config_path,
        "--log-level", "INFO",
    ]
    result = _run_cmd(cmd, f"library:{model_dir.parent.name}", timeout)
    return result["success"]


def preflight(domains: list, methods: list, *,
              skip_setup: bool, skip_library: bool,
              force_setup: bool, force_library: bool,
              dry_run: bool, timeout: int) -> dict:
    """
    Run one-shot per-domain prerequisites before launching trials.

    - Bottom clause setup is required by any GRAIL variant. Baselines that
      import pos_bc.json/neg_bc.json (one_shot, random_boost, uniform_boost)
      also depend on it. Other baselines don't, but setup is cheap and
      deterministic, so we always run it unless --skip-setup is passed.
    - Library generation is only needed if the `grail` method (with library)
      is in the selected methods. If only `grail_no_lib` is selected, we
      skip it to save LLM calls.
    """
    needs_library = "grail" in methods and not skip_library
    status: dict = {"setup": {}, "library": {}}

    if skip_setup and not needs_library:
        logger.info("Preflight skipped (--skip-setup and no library needed).")
        return status

    logger.info(f"{'═' * 60}")
    logger.info("PREFLIGHT: per-domain setup and library generation")
    logger.info(f"{'═' * 60}")

    for domain in domains:
        config_path = CONFIGS[domain]
        logger.info(f"\n── {domain} ──")

        # Dataset setup
        if skip_setup:
            logger.info(f"  [setup] skipped (--skip-setup)")
            status["setup"][domain] = "skipped"
        elif dry_run:
            logger.info(f"  [setup] DRY RUN: would run setup_dataset.py on {config_path}")
            status["setup"][domain] = "dry_run"
        else:
            ok = _run_setup(config_path, force=force_setup, timeout=timeout)
            status["setup"][domain] = "ok" if ok else "failed"
            if not ok:
                logger.error(f"  [setup] FAILED for {domain} — trials for this domain will likely fail")

        # Library generation (only if grail is in the method list)
        if not needs_library:
            status["library"][domain] = "not_needed"
            continue
        if dry_run:
            logger.info(f"  [library] DRY RUN: would run generate_library.py on {config_path}")
            status["library"][domain] = "dry_run"
        else:
            ok = _run_library_gen(config_path, force=force_library, timeout=timeout)
            status["library"][domain] = "ok" if ok else "failed"
            if not ok:
                logger.warning(
                    f"  [library] FAILED for {domain} — `grail` will fall back "
                    f"to no-library mode for this domain"
                )

    return status


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run GRAIL experiments across domains, baselines, and trials",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--domains", nargs="+", default=list(CONFIGS.keys()),
        choices=list(CONFIGS.keys()),
        help="Domains to run (default: all)",
    )
    parser.add_argument(
        "--baselines", nargs="+", default=list(METHODS.keys()),
        choices=list(METHODS.keys()),
        help="Methods/baselines to run (default: all)",
    )
    parser.add_argument(
        "--trials", type=int, default=5,
        help="Number of trials per (domain, method) pair (default: 5)",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help="Explicit seed list (overrides --trials; e.g., --seeds 42 123 456)",
    )
    parser.add_argument(
        "--iterations", type=int, default=30,
        help="Boosting iterations for GRAIL and iterative baselines (default: 30)",
    )
    parser.add_argument(
        "--output-dir", default="experiment_results",
        help="Top-level output directory (default: experiment_results)",
    )
    parser.add_argument(
        "--timeout", type=int, default=3600,
        help="Timeout per trial in seconds (default: 3600 = 1 hour)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without executing",
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip trials that already have a results.json file",
    )
    parser.add_argument(
        "--skip-setup", action="store_true",
        help="Skip per-domain bottom-clause setup (assume already done)",
    )
    parser.add_argument(
        "--force-setup", action="store_true",
        help="Force re-running scripts/setup_dataset.py even if bottom clauses exist",
    )
    parser.add_argument(
        "--skip-library", action="store_true",
        help="Skip auxiliary predicate library generation (grail variant will run without it)",
    )
    parser.add_argument(
        "--force-library", action="store_true",
        help="Force re-running scripts/generate_library.py even if lib.json exists",
    )
    parser.add_argument(
        "--preflight-timeout", type=int, default=1800,
        help="Timeout for setup and library-generation steps in seconds (default: 1800)",
    )
    args = parser.parse_args()

    seeds = args.seeds if args.seeds else [42 + i * 17 for i in range(args.trials)]
    jobs = list(itertools.product(args.domains, args.baselines, seeds))

    logger.info(f"Experiment matrix: {len(args.domains)} domains × "
                f"{len(args.baselines)} methods × {len(seeds)} trials "
                f"= {len(jobs)} total runs")
    logger.info(f"Domains:  {args.domains}")
    logger.info(f"Methods:  {args.baselines}")
    logger.info(f"Seeds:    {seeds}")
    logger.info(f"Output:   {args.output_dir}")

    if args.dry_run:
        logger.info("─── DRY RUN ─── (no commands will be executed)")

    # ── Preflight: per-domain setup and library generation ──
    preflight_status = preflight(
        domains=args.domains,
        methods=args.baselines,
        skip_setup=args.skip_setup,
        skip_library=args.skip_library,
        force_setup=args.force_setup,
        force_library=args.force_library,
        dry_run=args.dry_run,
        timeout=args.preflight_timeout,
    )

    manifest = []

    for idx, (domain, method, seed) in enumerate(jobs, 1):
        trial_out = _trial_dir(args.output_dir, domain, method, seed)
        label = f"{idx}/{len(jobs)} {domain}/{method}/seed={seed}"
        logger.info(f"{'─' * 60}")
        logger.info(f"[{label}]")

        # Skip if already done
        summary_file = trial_out / "trial_summary.json"
        if args.skip_existing and summary_file.exists():
            logger.info(f"  Skipping (already exists: {summary_file})")
            existing = json.loads(summary_file.read_text())
            manifest.append(existing)
            continue

        config_path = CONFIGS[domain]
        method_info = METHODS[method]

        # Dry-run: show command without touching disk
        if args.dry_run:
            if method_info["type"] == "grail":
                preview = _build_grail_cmd(config_path, trial_out, seed,
                                           args.iterations, no_library=False)
            elif method_info["type"] == "grail_no_lib":
                preview = _build_grail_cmd(config_path, trial_out, seed,
                                           args.iterations, no_library=True)
            elif method_info["type"] == "baseline":
                preview = _build_baseline_cmd(
                    config_path,
                    method_info["baseline_name"],
                    args.iterations,
                    method_info.get("extra_args", []),
                )
            else:
                logger.error(f"  Unknown method type: {method_info['type']}")
                continue
            logger.info(f"  CMD: {' '.join(preview)}")
            continue

        trial_out.mkdir(parents=True, exist_ok=True)

        # Patch config with trial seed and output dir
        patched_config = _patch_config_seed(
            config_path, seed, str(trial_out)
        )

        # Clear model checkpoint to avoid cross-trial contamination
        _clear_model_checkpoint(config_path)

        # Build command
        if method_info["type"] == "grail":
            cmd = _build_grail_cmd(patched_config, trial_out, seed,
                                   args.iterations, no_library=False)
        elif method_info["type"] == "grail_no_lib":
            cmd = _build_grail_cmd(patched_config, trial_out, seed,
                                   args.iterations, no_library=True)
        elif method_info["type"] == "baseline":
            cmd = _build_baseline_cmd(
                patched_config,
                method_info["baseline_name"],
                args.iterations,
                method_info.get("extra_args", []),
            )
        else:
            logger.error(f"  Unknown method type: {method_info['type']}")
            continue

        # Run
        run_result = _run_cmd(cmd, label, args.timeout)

        # Collect outputs
        collected = _collect_results(trial_out, domain, method)

        # Build trial summary
        trial_summary = {
            "domain": domain,
            "method": method,
            "seed": seed,
            "iterations": args.iterations,
            "success": run_result["success"],
            "elapsed_seconds": run_result["elapsed_seconds"],
            "metrics": collected.get("metrics"),
            "n_rules": len(collected.get("rules", collected.get("rules_detail", []))),
        }

        # Extract final metrics
        metrics_list = collected.get("metrics")
        if metrics_list and isinstance(metrics_list, list) and len(metrics_list) > 0:
            last = metrics_list[-1]
            trial_summary["final_auc_roc"] = last.get("auc_roc")
            trial_summary["final_auc_pr"] = last.get("auc_pr")
            trial_summary["final_log_loss"] = last.get("log_loss")

        # Save per-trial summary
        summary_file.write_text(json.dumps(trial_summary, indent=2))

        # Save collected rules separately
        if "rules" in collected:
            (trial_out / "rules.json").write_text(
                json.dumps(collected["rules"], indent=2)
            )
        if "rules_detail" in collected:
            (trial_out / "rules_detail.json").write_text(
                json.dumps(collected["rules_detail"], indent=2)
            )

        manifest.append(trial_summary)

        logger.info(
            f"  Result: success={run_result['success']}, "
            f"AUC-ROC={trial_summary.get('final_auc_roc', 'N/A')}, "
            f"elapsed={run_result['elapsed_seconds']}s"
        )

    # ── Save full experiment manifest ──
    if not args.dry_run:
        manifest_path = Path(args.output_dir) / "experiment_manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(
            {"preflight": preflight_status, "trials": manifest},
            indent=2,
        ))
        logger.info(f"\nExperiment manifest saved → {manifest_path}")
        logger.info(f"Run: python scripts/summarize_results.py "
                     f"--input {args.output_dir}")

    # ── Print quick summary table ──
    logger.info(f"\n{'═' * 70}")
    logger.info("EXPERIMENT SUMMARY")
    logger.info(f"{'═' * 70}")
    total = len(manifest)
    success = sum(1 for m in manifest if m.get("success"))
    logger.info(f"Total: {total} | Success: {success} | Failed: {total - success}")


if __name__ == "__main__":
    main()
