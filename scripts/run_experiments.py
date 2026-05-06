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

    # Run up to 4 trials concurrently; each trial writes console.log
    python scripts/run_experiments.py --jobs 4
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

CONFIGS_DIR = Path("configs")


def discover_configs() -> Dict[str, str]:
    configs: Dict[str, str] = {}
    for path in sorted(CONFIGS_DIR.glob("*.yaml")):
        configs[path.stem] = path.as_posix()
    return configs


CONFIGS = discover_configs()

# Methods and how to invoke them.
# "type" is one of: grail, grail_no_lib, baseline
# "baseline_name" is the --baseline arg to run_baseline.py (for type=baseline)
# "extra_args" are appended to the command line.
METHODS = {
    # GRAIL variants
    "grail": {
        "type": "grail",
        "uses_llm": True,
        "uses_library": True,
        "description": "GRAIL (full: LLM + boosting + library)",
    },
    "grail_no_lib": {
        "type": "grail_no_lib",
        "uses_llm": True,
        "uses_library": False,
        "description": "GRAIL without auxiliary predicate library",
    },
    # Traditional ILP
    "aleph_ilp": {
        "type": "baseline",
        "baseline_name": "aleph_ilp",
        "uses_llm": False,
        "uses_library": False,
        "extra_args": [],
        "description": "Aleph-style sequential covering",
    },
    # Gradient boosting baselines
    "boostsrl": {
        "type": "baseline",
        "baseline_name": "boostsrl",
        "uses_llm": False,
        "uses_library": False,
        "extra_args": [],
        "description": "BoostSRL: gradient boosting + beam search stumps",
    },
    "boosted_rrt": {
        "type": "baseline",
        "baseline_name": "boosted_rrt",
        "uses_llm": False,
        "uses_library": False,
        "extra_args": [],
        "description": "Boosted Relational Regression Trees",
    },
    "boosted_rdn": {
        "type": "baseline",
        "baseline_name": "boosted_rdn",
        "uses_llm": False,
        "uses_library": False,
        "extra_args": [],
        "description": "BoostedRDN via srlearn (Java)",
    },
    # Differentiable / neural baselines
    "alphailp": {
        "type": "baseline",
        "baseline_name": "alphailp",
        "uses_llm": False,
        "uses_library": False,
        "extra_args": [],
        "description": "AlphaILP: differentiable ILP with soft attention",
    },
    "neurallp": {
        "type": "baseline",
        "baseline_name": "neurallp",
        "uses_llm": False,
        "uses_library": False,
        "extra_args": [],
        "description": "NeuralLP: chain-of-relations scoring",
    },
    # Ablations
    "direct_llm": {
        "type": "baseline",
        "baseline_name": "direct_llm",
        "uses_llm": True,
        "uses_library": False,
        "extra_args": [],
        "description": "Direct LLM: per-example LLM classification (no rules)",
    },
    "one_shot": {
        "type": "baseline",
        "baseline_name": "one_shot",
        "uses_llm": True,
        "uses_library": False,
        "extra_args": [],
        "description": "One-shot LLM: single call → N rules + LR weights",
    },
    "random_boost": {
        "type": "baseline",
        "baseline_name": "random_boost",
        "uses_llm": False,
        "uses_library": False,
        "extra_args": [],
        "description": "Random boosting: GRAIL loop with random literal sampling",
    },
}


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _llm_tag(provider: Optional[str], model: Optional[str]) -> str:
    """
    Build a filesystem-safe tag identifying an LLM configuration.
    Example: ('anthropic', 'claude-opus-4-6') → 'anthropic-claude-opus-4-6'.
    Returns 'default' if provider/model are both unset (use config defaults).
    """
    if not provider and not model:
        return "default"
    parts: List[str] = []
    if provider:
        parts.append(provider.lower())
    if model:
        parts.append(model)
    tag = "-".join(parts)
    # Sanitize for filesystem
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in tag)


def _composite_method(method: str, llm_tag: str, uses_llm: bool) -> str:
    """
    Combine method name with the LLM tag so runs over different LLMs stay
    in separate subdirectories and appear as distinct rows in the summary.
    Non-LLM methods never get an llm suffix (it would be meaningless).
    """
    if not uses_llm or llm_tag == "default":
        return method
    return f"{method}__{llm_tag}"


def _trial_dir(base_output: str, domain: str, composite_method: str,
               seed: int) -> Path:
    return Path(base_output) / domain / composite_method / f"trial_{seed}"


def _build_grail_cmd(config_path: str, trial_out: Path, seed: int,
                     iterations: int, no_library: bool,
                     library_tag: Optional[str] = None) -> list:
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
    if library_tag and not no_library:
        cmd.extend(["--library-tag", library_tag])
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


def _patch_config_seed(
    config_path: str,
    seed: int,
    output_dir: str,
    llm_overrides: Optional[Dict[str, Any]] = None,
    model_dir: Optional[str] = None,
) -> str:
    """
    Read a YAML config, override seed / output_dir / llm fields, write to
    a temp file inside output_dir. Returns the patched config path.

    llm_overrides: dict with optional keys provider, model, api_key_file,
    temperature, request_delay. Missing keys leave the config value as-is.
    model_dir: optional per-trial data.model_dir override. This isolates
    learned GRAIL checkpoints so parallel trials do not race on rules.json.
    """
    import yaml
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    raw.setdefault("experiment", {})["seed"] = seed
    raw["experiment"]["output_dir"] = output_dir
    if model_dir:
        raw.setdefault("data", {})["model_dir"] = model_dir

    if llm_overrides:
        raw.setdefault("llm", {})
        for k, v in llm_overrides.items():
            if v is not None:
                raw["llm"][k] = v

    patched_path = Path(output_dir) / "config_patched.yaml"
    patched_path.parent.mkdir(parents=True, exist_ok=True)
    with open(patched_path, "w") as f:
        yaml.dump(raw, f, default_flow_style=False, sort_keys=False)
    return str(patched_path)


def _run_cmd(
    cmd: list,
    label: str,
    timeout: int,
    log_path: Optional[Path] = None,
    live_logs: bool = True,
    env: Optional[Dict[str, str]] = None,
) -> dict:
    """Execute a command and return status dict (stream logs live)."""
    logger.info(f"  [{label}] Running: {' '.join(cmd)}")
    start = time.time()
    log_file = None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("w", encoding="utf-8")
        log_file.write(f"$ {' '.join(cmd)}\n")
        log_file.write(f"# label: {label}\n")
        log_file.flush()
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        output_tail: List[str] = []
        while True:
            line = proc.stdout.readline() if proc.stdout else ""
            if not line and proc.poll() is not None:
                break
            if line:
                if log_file:
                    log_file.write(line)
                if live_logs:
                    logger.info(f"[{label}] {line.rstrip()}")
                output_tail.append(line)
                if len(output_tail) > 2000:
                    output_tail = output_tail[-2000:]
        returncode = proc.wait(timeout=1)
        elapsed = time.time() - start
        if log_file:
            log_file.write(f"\n# returncode: {returncode}\n")
            log_file.write(f"# elapsed_seconds: {elapsed:.1f}\n")
        success = returncode == 0
        combined_tail = "".join(output_tail)
        if not success:
            logger.warning(f"  [{label}] FAILED (exit {returncode}) "
                           f"after {elapsed:.0f}s")
            logger.warning(f"  output tail: {combined_tail[-500:]}")
        else:
            logger.info(f"  [{label}] Completed in {elapsed:.0f}s")
        return {
            "success": success,
            "returncode": returncode,
            "elapsed_seconds": round(elapsed, 1),
            "stdout": combined_tail[-2000:],
            "stderr": "",
            "log_file": str(log_path) if log_path else None,
        }
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        if log_file:
            log_file.write("\n# status: TIMEOUT\n")
            log_file.write(f"# elapsed_seconds: {elapsed:.1f}\n")
        if proc and proc.poll() is None:
            proc.kill()
        logger.error(f"  [{label}] TIMEOUT after {elapsed:.0f}s")
        return {
            "success": False,
            "returncode": -1,
            "elapsed_seconds": round(elapsed, 1),
            "stdout": "",
            "stderr": "TIMEOUT",
            "log_file": str(log_path) if log_path else None,
        }
    finally:
        if log_file:
            log_file.flush()
            log_file.close()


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
        trial_out / "model" / "rules.json",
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


def _prepare_trial_model_dir(config_path: str, trial_out: Path) -> Path:
    """
    Copy preflight model artifacts into a per-trial model directory.

    GRAIL writes learned checkpoints to data.model_dir/rules.json. The base
    configs point every trial for a domain at the same model_dir, so concurrent
    trials would otherwise delete or overwrite each other's checkpoints.
    """
    src = _model_dir_of(config_path)
    dst = trial_out / "model"
    if dst.exists():
        shutil.rmtree(dst)
    if src.exists():
        shutil.copytree(src, dst)
    else:
        dst.mkdir(parents=True, exist_ok=True)

    rules_file = dst / "rules.json"
    if rules_file.exists():
        rules_file.unlink()
    return dst


def _run_setup(config_path: str, force: bool, timeout: int,
               live_logs: bool = True, jobs: int = 0,
               env: Optional[Dict[str, str]] = None) -> bool:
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
    if jobs:
        cmd.extend(["--jobs", str(jobs)])
    if force:
        cmd.append("--force")
    result = _run_cmd(cmd, f"setup:{model_dir.parent.name}", timeout,
                      live_logs=live_logs, env=env)
    return result["success"]


def _run_library_gen(config_path: str, force: bool, timeout: int,
                     library_tag: Optional[str] = None,
                     live_logs: bool = True,
                     env: Optional[Dict[str, str]] = None) -> bool:
    """
    Run scripts/generate_library.py against the unpatched config.
    If library_tag is set, writes to lib.<tag>.json / lib.<tag>.pl so
    multiple LLMs can produce independent libraries side by side.
    """
    model_dir = _model_dir_of(config_path)
    if library_tag:
        lib_json = model_dir / f"lib.{library_tag}.json"
        lib_pl   = model_dir / f"lib.{library_tag}.pl"
    else:
        lib_json = model_dir / "lib.json"
        lib_pl   = model_dir / "lib.pl"
    label_suffix = f"[{library_tag}]" if library_tag else ""
    if not force and lib_json.exists() and lib_pl.exists():
        logger.info(f"  [library{label_suffix}] already present at {lib_json} — skipping")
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
    if library_tag:
        cmd.extend(["--library-tag", library_tag])
    result = _run_cmd(cmd, f"library{label_suffix}:{model_dir.parent.name}",
                      timeout, live_logs=live_logs, env=env)
    return result["success"]


def _write_preflight_config(base_config_path: str, llm_spec: Dict[str, Any]
                            ) -> str:
    """
    Write a temporary config for a preflight library generation run:
    same data/boosting sections, LLM section overridden from llm_spec.
    Stored under the model_dir so it sits next to the lib.*.json outputs.
    """
    import yaml
    with open(base_config_path) as f:
        raw = yaml.safe_load(f)

    raw.setdefault("llm", {})
    for k in ("provider", "model", "api_key_file", "temperature",
              "request_delay"):
        if llm_spec.get(k) is not None:
            raw["llm"][k] = llm_spec[k]

    model_dir = Path(raw["data"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    out_path = model_dir / f"preflight_config_{llm_spec['tag']}.yaml"
    with open(out_path, "w") as f:
        yaml.dump(raw, f, default_flow_style=False, sort_keys=False)
    return str(out_path)


def preflight(domains: list, methods: list, llm_specs: List[Dict[str, Any]], *,
              skip_setup: bool, skip_library: bool,
              force_setup: bool, force_library: bool,
              dry_run: bool, timeout: int,
              live_logs: bool = True,
              setup_jobs: int = 0,
              preflight_jobs: int = 0) -> dict:
    """
    Run one-shot per-domain prerequisites before launching trials.

    - Bottom clause setup is domain-scoped (LLM-independent) and runs once
      per domain, unless --skip-setup is passed.
    - Library generation is scoped per (domain × LLM) and only runs if the
      `grail` method (with library) is in the selected methods. Each LLM's
      library is written to lib.<tag>.json / lib.<tag>.pl so they can
      coexist.
    """
    needs_library = any(METHODS[m].get("uses_library") for m in methods) \
                    and not skip_library
    status: dict = {"setup": {}, "library": {}}

    if skip_setup and not needs_library:
        logger.info("Preflight skipped (--skip-setup and no library needed).")
        return status

    logger.info(f"{'═' * 60}")
    logger.info("PREFLIGHT: per-domain setup and library generation")
    logger.info(f"{'═' * 60}")

    def _preflight_domain(domain: str) -> Tuple[str, Dict[str, Any]]:
        config_path = CONFIGS[domain]
        logger.info(f"\n── {domain} ──")
        domain_status: Dict[str, Any] = {"setup": None, "library": {}}

        # Dataset setup (LLM-independent, once per domain)
        if skip_setup:
            logger.info("  [setup] skipped (--skip-setup)")
            domain_status["setup"] = "skipped"
        elif dry_run:
            logger.info(f"  [setup] DRY RUN: would run setup_dataset.py on {config_path}")
            domain_status["setup"] = "dry_run"
        else:
            ok = _run_setup(config_path, force=force_setup, timeout=timeout,
                            live_logs=live_logs, jobs=setup_jobs)
            domain_status["setup"] = "ok" if ok else "failed"
            if not ok:
                logger.error(f"  [setup] FAILED for {domain} — trials for this domain will likely fail")

        # Library generation: one per (domain × LLM)
        if not needs_library:
            domain_status["library"] = {"_": "not_needed"}
            return domain, domain_status

        for spec in llm_specs:
            tag = spec["tag"]
            if tag == "default":
                pre_config = config_path
                file_tag = None
            else:
                if dry_run:
                    pre_config = config_path
                else:
                    pre_config = _write_preflight_config(config_path, spec)
                file_tag = tag

            if dry_run:
                logger.info(
                    f"  [library:{tag}] DRY RUN: would run generate_library.py "
                    f"on {config_path} (provider={spec.get('provider')}, "
                    f"model={spec.get('model')}, library_tag={file_tag})"
                )
                domain_status["library"][tag] = "dry_run"
            else:
                ok = _run_library_gen(
                    pre_config, force=force_library, timeout=timeout,
                    library_tag=file_tag,
                    live_logs=live_logs,
                )
                domain_status["library"][tag] = "ok" if ok else "failed"
                if not ok:
                    logger.warning(
                        f"  [library:{tag}] FAILED for {domain} — `grail` "
                        f"will fall back to no-library mode for this "
                        f"(domain, LLM)"
                    )

        return domain, domain_status

    if dry_run or preflight_jobs <= 1:
        for domain in domains:
            d, dstatus = _preflight_domain(domain)
            status["setup"][d] = dstatus["setup"]
            status["library"][d] = dstatus["library"]
    else:
        max_workers = min(preflight_jobs, len(domains))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_preflight_domain, d): d for d in domains}
            for future in as_completed(futures):
                d, dstatus = future.result()
                status["setup"][d] = dstatus["setup"]
                status["library"][d] = dstatus["library"]

    return status


def _job_identity(job: Dict[str, Any], total: int, output_dir: str) -> Dict[str, Any]:
    """Compute derived labels and paths for one experiment job."""
    domain = job["domain"]
    method = job["method"]
    seed = job["seed"]
    spec = job["spec"]
    method_info = METHODS[method]
    uses_llm = method_info.get("uses_llm", False)
    composite = _composite_method(method, spec["tag"], uses_llm)
    trial_out = _trial_dir(output_dir, domain, composite, seed)
    llm_label = f" llm={spec['tag']}" if uses_llm and spec["tag"] != "default" else ""
    label = f"{job['index']}/{total} {domain}/{composite}/seed={seed}{llm_label}"
    return {
        "method_info": method_info,
        "uses_llm": uses_llm,
        "composite": composite,
        "trial_out": trial_out,
        "label": label,
    }


def _llm_overrides_for_job(uses_llm: bool, spec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return config LLM overrides for an LLM-scoped job, if any."""
    if uses_llm and spec["tag"] != "default":
        return {
            "provider": spec.get("provider"),
            "model": spec.get("model"),
            "api_key_file": spec.get("api_key_file"),
            "temperature": spec.get("temperature"),
        }
    return None


def _library_tag_for_job(method_info: Dict[str, Any], spec: Dict[str, Any]) -> Optional[str]:
    """Return the per-LLM library tag needed by GRAIL, if any."""
    if method_info.get("uses_library") and spec["tag"] != "default":
        return spec["tag"]
    return None


def _build_job_cmd(
    method_info: Dict[str, Any],
    config_path: str,
    trial_out: Path,
    seed: int,
    iterations: int,
    library_tag: Optional[str],
) -> Optional[List[str]]:
    """Build the subprocess command for one job."""
    if method_info["type"] == "grail":
        return _build_grail_cmd(
            config_path, trial_out, seed, iterations,
            no_library=False, library_tag=library_tag,
        )
    if method_info["type"] == "grail_no_lib":
        return _build_grail_cmd(
            config_path, trial_out, seed, iterations,
            no_library=True,
        )
    if method_info["type"] == "baseline":
        return _build_baseline_cmd(
            config_path,
            method_info["baseline_name"],
            iterations,
            method_info.get("extra_args", []),
        )
    return None


def _run_trial_job(job: Dict[str, Any], total: int, args) -> Dict[str, Any]:
    """Run one trial job and write its summary into the trial directory."""
    domain = job["domain"]
    method = job["method"]
    seed = job["seed"]
    spec = job["spec"]

    ident = _job_identity(job, total, args.output_dir)
    method_info = ident["method_info"]
    composite = ident["composite"]
    trial_out: Path = ident["trial_out"]
    label = ident["label"]

    summary_file = trial_out / "trial_summary.json"
    if args.skip_existing and summary_file.exists():
        existing = json.loads(summary_file.read_text())
        existing.setdefault("skipped_existing", True)
        return existing

    config_path = CONFIGS[domain]
    llm_overrides = _llm_overrides_for_job(ident["uses_llm"], spec)
    library_tag = _library_tag_for_job(method_info, spec)

    trial_out.mkdir(parents=True, exist_ok=True)
    trial_model_dir = _prepare_trial_model_dir(config_path, trial_out)

    patched_config = _patch_config_seed(
        config_path,
        seed,
        str(trial_out),
        llm_overrides=llm_overrides,
        model_dir=str(trial_model_dir),
    )

    _clear_model_checkpoint(patched_config)

    cmd = _build_job_cmd(
        method_info,
        patched_config,
        trial_out,
        seed,
        args.iterations,
        library_tag,
    )
    if cmd is None:
        raise ValueError(f"Unknown method type: {method_info['type']}")

    log_file = trial_out / "console.log"
    env = os.environ.copy()
    gpu_id = None
    if args.gpus is not None and len(args.gpus) > 0:
        gpu_id = args.gpus[(job["index"] - 1) % len(args.gpus)]
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    run_result = _run_cmd(cmd, label, args.timeout, log_path=log_file,
                          live_logs=args.live_logs, env=env)
    collected = _collect_results(trial_out, domain, method)

    trial_summary = {
        "job_index": job["index"],
        "domain": domain,
        "method": method,
        "composite_method": composite,
        "llm_tag": spec["tag"],
        "llm_provider": spec.get("provider"),
        "llm_model": spec.get("model"),
        "seed": seed,
        "iterations": args.iterations,
        "success": run_result["success"],
        "returncode": run_result["returncode"],
        "elapsed_seconds": run_result["elapsed_seconds"],
        "log_file": run_result.get("log_file"),
        "metrics": collected.get("metrics"),
        "n_rules": len(collected.get("rules", collected.get("rules_detail", []))),
    }

    metrics_list = collected.get("metrics")
    if metrics_list and isinstance(metrics_list, list) and len(metrics_list) > 0:
        last = metrics_list[-1]
        trial_summary["final_auc_roc"] = last.get("auc_roc")
        trial_summary["final_auc_pr"] = last.get("auc_pr")
        trial_summary["final_log_loss"] = last.get("log_loss")
        trial_summary["final_accuracy"] = last.get("accuracy")
        trial_summary["final_precision"] = last.get("precision")
        trial_summary["final_recall"] = last.get("recall")
        trial_summary["final_f1"] = last.get("f1")
        trial_summary["final_brier"] = last.get("brier")

    summary_file.write_text(json.dumps(trial_summary, indent=2))

    if metrics_list is not None:
        (trial_out / "metrics.json").write_text(
            json.dumps(metrics_list, indent=2)
        )
    if "rules" in collected:
        (trial_out / "rules.json").write_text(
            json.dumps(collected["rules"], indent=2)
        )
    if "rules_detail" in collected:
        (trial_out / "rules_detail.json").write_text(
            json.dumps(collected["rules_detail"], indent=2)
        )

    return trial_summary


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main():
    global CONFIGS
    CONFIGS = discover_configs()

    parser = argparse.ArgumentParser(
        description="Run GRAIL experiments across domains, baselines, and trials",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    if not CONFIGS:
        parser.error(f"No config files found in {CONFIGS_DIR.as_posix()}")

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
        "--iterations", type=int, default=10,
        help="Boosting iterations for GRAIL and iterative baselines (default: 10)",
    )
    parser.add_argument(
        "--output-dir", default="results/neurips",
        help="Top-level output directory (default: results/neurips)",
    )
    parser.add_argument(
        "--timeout", type=int, default=3600,
        help="Timeout per trial in seconds (default: 3600 = 1 hour)",
    )
    parser.add_argument(
        "--jobs", type=int, default=None,
        help=(
            "Number of trial jobs to run concurrently "
            "(default: min(4, CPU count); use 1 for serial execution)"
        ),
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
    parser.add_argument(
        "--setup-jobs", type=int, default=0,
        help="Parallel workers for setup_dataset.py "
             "(default: auto based on CPU count)",
    )
    parser.add_argument(
        "--preflight-jobs", type=int, default=0,
        help="Parallel domains during preflight "
             "(default: auto based on CPU count)",
    )
    parser.add_argument(
        "--gpus", default=None,
        help="Comma-separated GPU ids to round-robin across trial jobs "
             "(e.g. '0,1,2'). If unset, no GPU pinning is applied.",
    )
    parser.add_argument(
        "--live-logs", action="store_true",
        help="Stream per-trial stdout to the console while running",
    )
    parser.add_argument(
        "--no-live-logs", action="store_true",
        help="Disable live log streaming (still writes console.log)",
    )
    # LLM override flags
    parser.add_argument(
        "--llm", action="append", default=None,
        help=(
            "Repeatable: one LLM specification as "
            "provider:model[:api_key_file]. Examples: "
            "'anthropic:claude-opus-4-6', "
            "'openai:gpt-4o-mini:keys/openai.txt', "
            "'gemini:gemini-2.5-flash'. Pass multiple --llm flags to "
            "sweep GRAIL over several LLMs; results land in separate "
            "sub-directories keyed by provider+model so they can be "
            "compared in the summary."
        ),
    )
    parser.add_argument(
        "--llm-provider", default=None,
        help="Shortcut for a single LLM: provider (gemini/openai/anthropic)",
    )
    parser.add_argument(
        "--llm-model", default=None,
        help="Shortcut for a single LLM: model name (e.g. claude-opus-4-6)",
    )
    parser.add_argument(
        "--llm-key-file", default=None,
        help="Shortcut for a single LLM: API key file path override",
    )
    parser.add_argument(
        "--llm-temperature", type=float, default=None,
        help="Override LLM temperature for all LLM-based methods",
    )
    args = parser.parse_args()
    if args.jobs is None:
        args.jobs = max(1, min(4, os.cpu_count() or 1))
    if args.jobs < 1:
        parser.error("--jobs must be >= 1")
    if args.setup_jobs < 0:
        parser.error("--setup-jobs must be >= 0")
    if args.setup_jobs == 0:
        cpu_count = os.cpu_count() or 1
        args.setup_jobs = max(1, min(24, cpu_count))
    if args.preflight_jobs < 0:
        parser.error("--preflight-jobs must be >= 0")
    if args.preflight_jobs == 0:
        cpu_count = os.cpu_count() or 1
        args.preflight_jobs = max(1, min(8, cpu_count))
    if args.gpus:
        args.gpus = [g.strip() for g in args.gpus.split(",") if g.strip() != ""]
    else:
        args.gpus = None
    if args.no_live_logs:
        args.live_logs = False
    if not args.live_logs and not args.no_live_logs:
        args.live_logs = True

    seeds = args.seeds if args.seeds else [42 + i * 17 for i in range(args.trials)]

    # ── Resolve LLM specs ──
    llm_specs: List[Dict[str, Any]] = []
    if args.llm:
        for spec_str in args.llm:
            parts = spec_str.split(":")
            if len(parts) < 2 or len(parts) > 3:
                parser.error(
                    f"Invalid --llm value '{spec_str}'. "
                    f"Expected 'provider:model' or 'provider:model:key_file'."
                )
            provider = parts[0]
            model = parts[1]
            key_file = parts[2] if len(parts) == 3 else None
            llm_specs.append({
                "provider": provider,
                "model": model,
                "api_key_file": key_file,
                "temperature": args.llm_temperature,
                "tag": _llm_tag(provider, model),
            })
    elif args.llm_provider or args.llm_model:
        llm_specs.append({
            "provider": args.llm_provider,
            "model": args.llm_model,
            "api_key_file": args.llm_key_file,
            "temperature": args.llm_temperature,
            "tag": _llm_tag(args.llm_provider, args.llm_model),
        })
    else:
        # No LLM override — each config's default LLM is used, tag="default".
        llm_specs.append({
            "provider": None,
            "model": None,
            "api_key_file": None,
            "temperature": args.llm_temperature,
            "tag": "default",
        })

    # Partition methods into LLM-dependent and LLM-independent. Non-LLM
    # methods ignore the LLM sweep and run once per (domain, seed).
    llm_methods = [m for m in args.baselines if METHODS[m].get("uses_llm")]
    non_llm_methods = [m for m in args.baselines if not METHODS[m].get("uses_llm")]

    # Build job list: LLM methods get Cartesian product with llm_specs,
    # non-LLM methods get a single pseudo-spec (tag="default").
    default_spec = {
        "provider": None, "model": None, "api_key_file": None,
        "temperature": None, "tag": "default",
    }
    jobs: List[Dict[str, Any]] = []
    job_index = 1
    for domain, seed in itertools.product(args.domains, seeds):
        for method in llm_methods:
            for spec in llm_specs:
                jobs.append({
                    "index": job_index,
                    "domain": domain,
                    "method": method,
                    "seed": seed,
                    "spec": spec,
                })
                job_index += 1
        for method in non_llm_methods:
            jobs.append({
                "index": job_index,
                "domain": domain,
                "method": method,
                "seed": seed,
                "spec": default_spec,
            })
            job_index += 1

    logger.info(f"Experiment matrix: {len(args.domains)} domains × "
                f"{len(args.baselines)} methods × {len(seeds)} trials × "
                f"{len(llm_specs)} LLM spec(s) "
                f"= {len(jobs)} total runs")
    logger.info(f"Domains:  {args.domains}")
    logger.info(f"Methods:  {args.baselines}")
    logger.info(f"Seeds:    {seeds}")
    logger.info(f"LLMs:     {[s['tag'] for s in llm_specs]}")
    logger.info(f"Output:   {args.output_dir}")
    logger.info(f"Jobs:     {args.jobs}")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    run_info_path = output_root / "run_info.json"
    if not run_info_path.exists():
        run_info_path.write_text(json.dumps({
            "output_dir": args.output_dir,
            "domains": args.domains,
            "methods": args.baselines,
            "seeds": seeds,
            "llm_tags": [s["tag"] for s in llm_specs],
            "iterations": args.iterations,
            "jobs": args.jobs,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, indent=2))
        logger.info(f"Run metadata written → {run_info_path}")

    if args.jobs > (os.cpu_count() or 1) * 4:
        logger.warning(
            f"Jobs ({args.jobs}) is much larger than CPU count "
            f"({os.cpu_count() or 1}); this can stall or thrash."
        )

    if args.dry_run:
        logger.info("─── DRY RUN ─── (no commands will be executed)")

    # ── Preflight: per-domain setup and per-(domain, LLM) library generation ──
    preflight_status = preflight(
        domains=args.domains,
        methods=args.baselines,
        llm_specs=llm_specs,
        skip_setup=args.skip_setup,
        skip_library=args.skip_library,
        force_setup=args.force_setup,
        force_library=args.force_library,
        dry_run=args.dry_run,
        timeout=args.preflight_timeout,
        live_logs=args.live_logs,
        setup_jobs=args.setup_jobs,
        preflight_jobs=args.preflight_jobs,
    )

    manifest = []

    if args.dry_run:
        for job in jobs:
            ident = _job_identity(job, len(jobs), args.output_dir)
            method_info = ident["method_info"]
            config_path = CONFIGS[job["domain"]]
            llm_overrides = _llm_overrides_for_job(ident["uses_llm"], job["spec"])
            library_tag = _library_tag_for_job(method_info, job["spec"])
            preview = _build_job_cmd(
                method_info,
                config_path,
                ident["trial_out"],
                job["seed"],
                args.iterations,
                library_tag,
            )
            logger.info(f"{'─' * 60}")
            logger.info(f"[{ident['label']}]")
            if preview is None:
                logger.error(f"  Unknown method type: {method_info['type']}")
                continue
            if llm_overrides:
                override_str = " ".join(
                    f"{k}={v}" for k, v in llm_overrides.items() if v
                )
                logger.info(f"  LLM overrides: {override_str}")
            logger.info(f"  CMD: {' '.join(preview)}")
    else:
        logger.info(f"Launching {len(jobs)} trial jobs with {args.jobs} worker(s)")
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            futures = {
                executor.submit(_run_trial_job, job, len(jobs), args): job
                for job in jobs
            }
            for future in as_completed(futures):
                job = futures[future]
                ident = _job_identity(job, len(jobs), args.output_dir)
                try:
                    trial_summary = future.result()
                except Exception as exc:
                    trial_summary = {
                        "job_index": job["index"],
                        "domain": job["domain"],
                        "method": job["method"],
                        "composite_method": ident["composite"],
                        "llm_tag": job["spec"]["tag"],
                        "llm_provider": job["spec"].get("provider"),
                        "llm_model": job["spec"].get("model"),
                        "seed": job["seed"],
                        "iterations": args.iterations,
                        "success": False,
                        "returncode": None,
                        "elapsed_seconds": 0.0,
                        "log_file": str(ident["trial_out"] / "console.log"),
                        "error": repr(exc),
                        "metrics": None,
                        "n_rules": 0,
                    }
                    ident["trial_out"].mkdir(parents=True, exist_ok=True)
                    (ident["trial_out"] / "trial_summary.json").write_text(
                        json.dumps(trial_summary, indent=2)
                    )
                    logger.exception(f"  [{ident['label']}] worker crashed")

                manifest.append(trial_summary)
                if trial_summary.get("skipped_existing"):
                    logger.info(
                        f"  [{ident['label']}] Skipped existing summary"
                    )
                else:
                    logger.info(
                        f"  [{ident['label']}] Result: "
                        f"success={trial_summary.get('success')}, "
                        f"AUC-ROC={trial_summary.get('final_auc_roc', 'N/A')}, "
                        f"F1={trial_summary.get('final_f1', 'N/A')}, "
                        f"elapsed={trial_summary.get('elapsed_seconds')}s, "
                        f"log={trial_summary.get('log_file')}"
                    )

        manifest.sort(key=lambda m: m.get("job_index", 0))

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
