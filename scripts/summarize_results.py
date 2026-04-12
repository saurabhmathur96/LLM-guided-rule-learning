#!/usr/bin/env python3
"""
Consolidate and summarize results from a multi-trial experiment run.

Reads the directory tree produced by `scripts/run_experiments.py`:

    experiment_results/
        {domain}/
            {method}/
                trial_{seed}/
                    trial_summary.json   # per-trial summary (success, metrics, n_rules)
                    rules.json           # learned rules (if applicable)
                    rules_detail.json    # detailed metric/rule entries
                    {domain}/train_metrics.json   # GRAIL per-iteration test metrics
                    {domain}/{baseline}.json      # baseline per-iteration metrics

And produces, in `<output>/`:

    summary.json                 # full structured statistics
    summary_table.md             # markdown comparison tables (per domain + global)
    summary_table.tex            # LaTeX comparison tables
    step_curves.csv              # per-iteration metrics for plotting
    library_ablation.md          # GRAIL vs grail_no_lib head-to-head
    rules_by_method.md           # consolidated learned rules per (domain, method)
    per_trial_metrics.csv        # raw per-trial final metrics (long format)

Usage:
    python scripts/summarize_results.py --input experiment_results
    python scripts/summarize_results.py --input experiment_results --output paper_tables
    python scripts/summarize_results.py --input experiment_results --metric auc_pr
"""

import argparse
import csv
import json
import logging
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("summarize")


# ──────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────

METRIC_KEYS = ("auc_roc", "auc_pr", "log_loss")


def _split_method_llm(composite: str) -> tuple:
    """
    Split a composite method label of the form ``method__llm_tag`` into
    ``(base_method, llm_tag)``. Returns ``(composite, "default")`` if
    there is no ``__`` separator.
    """
    if "__" in composite:
        base, tag = composite.split("__", 1)
        return base, tag
    return composite, "default"


def _safe_load_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text())
    except Exception as e:
        logger.warning(f"  Failed to load {path}: {e}")
        return None


def _find_metrics_file(trial_dir: Path, domain: str, method: str) -> Optional[Path]:
    """
    Locate per-iteration metrics for a trial. Both GRAIL and baselines write to
    {trial_dir}/{domain}/<file>.json. Falls back to flat layout for safety.
    """
    candidates = [
        trial_dir / domain / "train_metrics.json",        # GRAIL
        trial_dir / "train_metrics.json",
        trial_dir / domain / f"{method}.json",            # baselines
        trial_dir / f"{method}.json",
    ]
    # Also try common baseline_name fallbacks if the method label differs.
    for c in candidates:
        if c.exists():
            return c
    # Last-resort: any *.json under the {domain} subdir that looks like metrics.
    domain_subdir = trial_dir / domain
    if domain_subdir.is_dir():
        for f in sorted(domain_subdir.glob("*.json")):
            if f.name in ("config_used.yaml", "rules.json"):
                continue
            data = _safe_load_json(f)
            if isinstance(data, list) and data and isinstance(data[0], dict) \
                    and "auc_roc" in data[0]:
                return f
    return None


def _find_rules_file(trial_dir: Path, domain: str, method: str) -> Optional[Path]:
    """Locate learned rules for a trial (if any)."""
    candidates = [
        trial_dir / "rules.json",                              # collected by runner
        trial_dir / domain / "rules.json",                     # GRAIL checkpoint
        trial_dir / "rules_detail.json",                       # collected by runner
        trial_dir / domain / f"{method}_rules.json",           # baselines
        trial_dir / f"{method}_rules.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _extract_rule_strings(rules_data: Any) -> List[str]:
    """
    Normalise different rule storage formats to a list of rule strings.
    GRAIL stores [{"rule": "...", "w0": .., ...}]; baselines may store
    [{"clause": "..."}], or {"rules": [...]} dicts.
    """
    if rules_data is None:
        return []
    if isinstance(rules_data, dict):
        # GRAIL checkpoint: {"F0": ..., "rules": [...]}
        if "rules" in rules_data and isinstance(rules_data["rules"], list):
            return _extract_rule_strings(rules_data["rules"])
        # one_shot baseline summary: {"rules": [...], "weights": [...]}
        for key in ("rules", "clauses", "items"):
            if key in rules_data and isinstance(rules_data[key], list):
                return _extract_rule_strings(rules_data[key])
        return []
    if isinstance(rules_data, list):
        out = []
        for item in rules_data:
            if isinstance(item, str):
                out.append(item.strip())
            elif isinstance(item, dict):
                for key in ("rule", "clause", "body", "text"):
                    if key in item and isinstance(item[key], str):
                        out.append(item[key].strip())
                        break
        return out
    return []


def _final_metric(metrics_list: List[Dict[str, Any]], key: str) -> Optional[float]:
    """Return the metric of the final iteration (best-by-AUC for fairness)."""
    if not metrics_list:
        return None
    # Use the last iteration as "final" — matches eval_test.json convention.
    last = metrics_list[-1]
    val = last.get(key)
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    return float(val)


# ──────────────────────────────────────────────────────────────────────
# Statistics
# ──────────────────────────────────────────────────────────────────────

def _agg_stats(values: List[float]) -> Dict[str, Optional[float]]:
    """Mean / std / median / min / max for a list of metric values."""
    clean = [v for v in values if v is not None and not math.isnan(v)]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "median": None,
                "min": None, "max": None}
    if len(clean) == 1:
        v = clean[0]
        return {"n": 1, "mean": v, "std": 0.0, "median": v, "min": v, "max": v}
    return {
        "n":      len(clean),
        "mean":   statistics.mean(clean),
        "std":    statistics.stdev(clean),
        "median": statistics.median(clean),
        "min":    min(clean),
        "max":    max(clean),
    }


def _stderr(stats: Dict[str, Optional[float]]) -> Optional[float]:
    if stats["n"] <= 1 or stats["std"] is None:
        return 0.0
    return stats["std"] / math.sqrt(stats["n"])


def _curve_average(curves: List[List[Dict[str, Any]]],
                   key: str) -> List[Dict[str, float]]:
    """
    Average a metric across trials by iteration index.
    Trials may have different lengths (some skip iterations); we align by
    iteration ordinal and take the mean of whoever reported that step.
    """
    if not curves:
        return []
    max_len = max(len(c) for c in curves)
    rows = []
    for i in range(max_len):
        vals = []
        for c in curves:
            if i < len(c):
                v = c[i].get(key)
                if v is not None and not math.isnan(float(v)):
                    vals.append(float(v))
        if not vals:
            continue
        rows.append({
            "step":   i + 1,
            "n":      len(vals),
            "mean":   statistics.mean(vals),
            "std":    statistics.stdev(vals) if len(vals) > 1 else 0.0,
        })
    return rows


# ──────────────────────────────────────────────────────────────────────
# Tree walk
# ──────────────────────────────────────────────────────────────────────

def collect_results(input_dir: Path) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """
    Walk experiment_results/{domain}/{method}/trial_*/ and gather per-trial data.
    Returns: { (domain, method): [trial_data, ...] }
    """
    results: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    if not input_dir.is_dir():
        logger.error(f"Input directory does not exist: {input_dir}")
        return results

    for domain_dir in sorted(input_dir.iterdir()):
        if not domain_dir.is_dir():
            continue
        domain = domain_dir.name
        for method_dir in sorted(domain_dir.iterdir()):
            if not method_dir.is_dir():
                continue
            method = method_dir.name
            for trial_dir in sorted(method_dir.iterdir()):
                if not trial_dir.is_dir() or not trial_dir.name.startswith("trial_"):
                    continue
                seed = trial_dir.name.replace("trial_", "")

                # Per-trial summary written by run_experiments.py
                summary_file = trial_dir / "trial_summary.json"
                summary = _safe_load_json(summary_file) or {}

                # Per-iteration metrics curve (raw)
                metrics_file = _find_metrics_file(trial_dir, domain, method)
                metrics_list = _safe_load_json(metrics_file) if metrics_file else None
                if not isinstance(metrics_list, list):
                    metrics_list = []

                # Rules
                rules_file = _find_rules_file(trial_dir, domain, method)
                rules_data = _safe_load_json(rules_file) if rules_file else None
                rule_strings = _extract_rule_strings(rules_data)

                results[(domain, method)].append({
                    "seed": seed,
                    "trial_dir": str(trial_dir),
                    "success": summary.get("success", bool(metrics_list)),
                    "elapsed_seconds": summary.get("elapsed_seconds"),
                    "metrics": metrics_list,
                    "n_rules": len(rule_strings) if rule_strings
                               else summary.get("n_rules", 0),
                    "rules": rule_strings,
                    "final_auc_roc":  _final_metric(metrics_list, "auc_roc"),
                    "final_auc_pr":   _final_metric(metrics_list, "auc_pr"),
                    "final_log_loss": _final_metric(metrics_list, "log_loss"),
                })

    return results


# ──────────────────────────────────────────────────────────────────────
# Aggregation
# ──────────────────────────────────────────────────────────────────────

def aggregate(results: Dict[Tuple[str, str], List[Dict[str, Any]]]
              ) -> Dict[str, Any]:
    """Compute per-(domain, method) statistics."""
    agg: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)

    for (domain, method), trials in results.items():
        successful = [t for t in trials if t["success"]]
        agg[domain][method] = {
            "n_trials":         len(trials),
            "n_successful":     len(successful),
            "auc_roc":          _agg_stats([t["final_auc_roc"]  for t in trials]),
            "auc_pr":           _agg_stats([t["final_auc_pr"]   for t in trials]),
            "log_loss":         _agg_stats([t["final_log_loss"] for t in trials]),
            "n_rules":          _agg_stats([t["n_rules"]        for t in trials
                                            if t["n_rules"] is not None]),
            "elapsed_seconds":  _agg_stats([t["elapsed_seconds"] for t in trials
                                            if t["elapsed_seconds"] is not None]),
            "step_curve_auc_roc":  _curve_average(
                [t["metrics"] for t in trials], "auc_roc"),
            "step_curve_auc_pr":   _curve_average(
                [t["metrics"] for t in trials], "auc_pr"),
            "step_curve_log_loss": _curve_average(
                [t["metrics"] for t in trials], "log_loss"),
        }
    return agg


# ──────────────────────────────────────────────────────────────────────
# Output: markdown tables
# ──────────────────────────────────────────────────────────────────────

def _fmt_mean_std(stats: Dict[str, Optional[float]], digits: int = 4) -> str:
    if stats["mean"] is None:
        return "—"
    if stats["n"] <= 1:
        return f"{stats['mean']:.{digits}f}"
    return f"{stats['mean']:.{digits}f} ± {stats['std']:.{digits}f}"


def render_markdown(agg: Dict[str, Any], primary_metric: str) -> str:
    lines: List[str] = []
    lines.append("# GRAIL Experiment Summary\n")
    lines.append(f"Primary metric: **{primary_metric}** "
                 f"(reported as mean ± std across trials).\n")

    # Per-domain tables
    for domain in sorted(agg.keys()):
        lines.append(f"\n## Domain: `{domain}`\n")
        methods = agg[domain]
        if not methods:
            lines.append("_no trials_\n")
            continue

        header = (
            "| Method | LLM | Trials | AUC-ROC | AUC-PR | Log-Loss "
            "| #Rules | Time (s) |"
        )
        sep = "|---|---|---|---|---|---|---|---|"
        lines.append(header)
        lines.append(sep)

        # Sort by descending primary metric mean for readability
        def sort_key(item):
            stats = item[1][primary_metric]
            return -(stats["mean"] if stats["mean"] is not None else -1e9)

        for composite, m in sorted(methods.items(), key=sort_key):
            base_method, llm_tag = _split_method_llm(composite)
            llm_display = llm_tag if llm_tag != "default" else "—"
            lines.append(
                f"| `{base_method}` "
                f"| {llm_display} "
                f"| {m['n_successful']}/{m['n_trials']} "
                f"| {_fmt_mean_std(m['auc_roc'])} "
                f"| {_fmt_mean_std(m['auc_pr'])} "
                f"| {_fmt_mean_std(m['log_loss'])} "
                f"| {_fmt_mean_std(m['n_rules'], digits=1)} "
                f"| {_fmt_mean_std(m['elapsed_seconds'], digits=0)} |"
            )

    # Cross-domain wins table
    lines.append("\n\n## Cross-Domain Method Ranking\n")
    lines.append(f"Number of domains where each (method, LLM) has the best mean **{primary_metric}**.\n")
    win_count: Counter = Counter()
    for domain, methods in agg.items():
        best_method = None
        best_mean = -math.inf
        for composite, m in methods.items():
            mean = m[primary_metric]["mean"]
            if mean is not None and mean > best_mean:
                best_mean = mean
                best_method = composite
        if best_method:
            win_count[best_method] += 1

    lines.append("| Method | LLM | Wins |")
    lines.append("|---|---|---|")
    for composite, wins in win_count.most_common():
        base_method, llm_tag = _split_method_llm(composite)
        llm_display = llm_tag if llm_tag != "default" else "—"
        lines.append(f"| `{base_method}` | {llm_display} | {wins} |")

    return "\n".join(lines) + "\n"


def render_llm_comparison(agg: Dict[str, Any], primary_metric: str) -> str:
    """
    For LLM-using methods, render a pivot table with rows = (domain, method)
    and columns = LLM. Each cell is mean ± std of the primary metric.
    This makes it obvious how GRAIL performance changes with the underlying LLM.
    """
    # Collect observed LLM tags for LLM-using methods
    observed: Dict[tuple, Dict[str, Dict]] = {}  # (domain, base) -> { llm_tag: stats }
    all_llms: set = set()
    for domain, methods in agg.items():
        for composite, m in methods.items():
            base, llm = _split_method_llm(composite)
            if llm == "default":
                continue
            observed.setdefault((domain, base), {})[llm] = m
            all_llms.add(llm)

    lines: List[str] = []
    lines.append("# LLM Comparison\n")
    if not observed:
        lines.append(
            "_No multi-LLM trials found. Run with_ `--llm provider:model` _flags "
            "to enable LLM comparison._\n"
        )
        return "\n".join(lines) + "\n"

    lines.append(
        f"Rows are **(domain, method)** pairs; columns are underlying LLMs. "
        f"Each cell shows mean ± std of **{primary_metric}** across trials. "
        f"Best LLM per row is shown in **bold**.\n"
    )

    sorted_llms = sorted(all_llms)
    header = "| Domain | Method | " + " | ".join(sorted_llms) + " |"
    sep = "|---|---|" + "".join("---|" for _ in sorted_llms)
    lines.append(header)
    lines.append(sep)

    for (domain, base_method) in sorted(observed.keys()):
        row_data = observed[(domain, base_method)]
        # Find best LLM in this row
        best_llm = None
        best_mean = -math.inf
        for llm, m in row_data.items():
            v = m[primary_metric]["mean"]
            if v is not None and v > best_mean:
                best_mean = v
                best_llm = llm

        cells = [f"`{domain}`", f"`{base_method}`"]
        for llm in sorted_llms:
            m = row_data.get(llm)
            if not m:
                cells.append("—")
                continue
            stats = m[primary_metric]
            txt = _fmt_mean_std(stats)
            if llm == best_llm:
                txt = f"**{txt}**"
            cells.append(txt)
        lines.append("| " + " | ".join(cells) + " |")

    # Per-LLM cross-domain wins
    lines.append("\n## Per-LLM Wins (across all (domain, method) rows)\n")
    win_count: Counter = Counter()
    for row_data in observed.values():
        best_llm = None
        best_mean = -math.inf
        for llm, m in row_data.items():
            v = m[primary_metric]["mean"]
            if v is not None and v > best_mean:
                best_mean = v
                best_llm = llm
        if best_llm:
            win_count[best_llm] += 1
    lines.append("| LLM | Wins |")
    lines.append("|---|---|")
    for llm, wins in win_count.most_common():
        lines.append(f"| {llm} | {wins} |")

    return "\n".join(lines) + "\n"


def render_latex(agg: Dict[str, Any], primary_metric: str) -> str:
    """Compact LaTeX table: rows = methods, cols = domains, cells = mean ± std."""
    domains = sorted(agg.keys())
    all_methods: List[str] = sorted({m for d in agg.values() for m in d.keys()})

    lines: List[str] = []
    lines.append("% GRAIL experiment summary table")
    lines.append("% Generated by scripts/summarize_results.py")
    lines.append(f"% Metric: {primary_metric}")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    metric_label = primary_metric.replace("_", r"\_")
    lines.append(
        r"\caption{Test " + metric_label
        + r" (mean $\pm$ std over trials). "
        + r"Best per column in \textbf{bold}.}"
    )
    col_spec = "l" + "c" * len(domains)
    lines.append(rf"\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")
    header = "Method & " + " & ".join(d.replace("_", r"\_") for d in domains) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    # Identify per-domain best mean
    best_per_domain: Dict[str, Optional[str]] = {}
    for d in domains:
        best_m, best_v = None, -math.inf
        for m in all_methods:
            stats = agg[d].get(m, {}).get(primary_metric, {})
            v = stats.get("mean") if stats else None
            if v is not None and v > best_v:
                best_v, best_m = v, m
        best_per_domain[d] = best_m

    for method in all_methods:
        cells = [method.replace("_", r"\_")]
        for d in domains:
            m = agg[d].get(method)
            if not m:
                cells.append("—")
                continue
            stats = m[primary_metric]
            if stats["mean"] is None:
                cells.append("—")
                continue
            mean_str = f"{stats['mean']:.3f}"
            std_str = f"{stats['std']:.3f}" if stats["n"] > 1 else "0.000"
            cell = rf"{mean_str} $\pm$ {std_str}"
            if best_per_domain[d] == method:
                cell = rf"\textbf{{{cell}}}"
            cells.append(cell)
        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


def render_step_curves_csv(agg: Dict[str, Any]) -> str:
    """Long-format CSV: domain,method,step,n,metric,mean,std for plotting."""
    rows: List[List[Any]] = []
    rows.append(["domain", "method", "metric", "step", "n", "mean", "std"])
    for domain, methods in agg.items():
        for method, m in methods.items():
            for metric_key, curve_key in [
                ("auc_roc",  "step_curve_auc_roc"),
                ("auc_pr",   "step_curve_auc_pr"),
                ("log_loss", "step_curve_log_loss"),
            ]:
                for entry in m.get(curve_key, []):
                    rows.append([
                        domain, method, metric_key,
                        entry["step"], entry["n"],
                        round(entry["mean"], 6),
                        round(entry["std"],  6),
                    ])
    out = []
    for r in rows:
        out.append(",".join(str(x) for x in r))
    return "\n".join(out) + "\n"


def render_per_trial_csv(results: Dict[Tuple[str, str], List[Dict[str, Any]]]) -> str:
    rows: List[List[Any]] = []
    rows.append([
        "domain", "method", "seed", "success", "n_rules",
        "elapsed_seconds", "final_auc_roc", "final_auc_pr", "final_log_loss",
    ])
    for (domain, method), trials in sorted(results.items()):
        for t in trials:
            rows.append([
                domain, method, t["seed"], t["success"], t["n_rules"],
                t["elapsed_seconds"] if t["elapsed_seconds"] is not None else "",
                t["final_auc_roc"]  if t["final_auc_roc"]  is not None else "",
                t["final_auc_pr"]   if t["final_auc_pr"]   is not None else "",
                t["final_log_loss"] if t["final_log_loss"] is not None else "",
            ])
    return "\n".join(",".join(str(x) for x in r) for r in rows) + "\n"


def render_library_ablation(agg: Dict[str, Any]) -> str:
    """Head-to-head comparison of GRAIL with vs without auxiliary library."""
    lines: List[str] = []
    lines.append("# Auxiliary Predicate Library — Ablation Study\n")
    lines.append("Comparison of GRAIL **with** vs **without** the LLM-generated "
                 "auxiliary predicate library, controlling for everything else.\n")
    lines.append("| Domain | Metric | GRAIL (with library) | GRAIL (no library) | Δ | Library |")
    lines.append("|---|---|---|---|---|---|")

    has_data = False
    for domain in sorted(agg.keys()):
        with_lib = agg[domain].get("grail")
        no_lib   = agg[domain].get("grail_no_lib")
        if not (with_lib and no_lib):
            continue
        has_data = True
        for metric in METRIC_KEYS:
            w = with_lib[metric]
            n = no_lib[metric]
            if w["mean"] is None or n["mean"] is None:
                continue
            delta = w["mean"] - n["mean"]
            # higher is better for AUC-ROC and AUC-PR; lower is better for log-loss
            improvement = (delta > 0) if metric != "log_loss" else (delta < 0)
            verdict = "**helps**" if improvement else "hurts"
            lines.append(
                f"| `{domain}` | {metric} "
                f"| {_fmt_mean_std(w)} "
                f"| {_fmt_mean_std(n)} "
                f"| {delta:+.4f} "
                f"| {verdict} |"
            )

    if not has_data:
        lines.append("\n_No paired (grail, grail_no_lib) trials found._\n")
    return "\n".join(lines) + "\n"


def render_rules_report(results: Dict[Tuple[str, str], List[Dict[str, Any]]]
                        ) -> str:
    """Consolidate learned rules across trials per (domain, method)."""
    lines: List[str] = []
    lines.append("# Learned Rules — Consolidated Across Trials\n")
    lines.append(
        "For each (domain, method) pair, rules are aggregated across trials. "
        "Frequency counts how many trials produced an identical rule string.\n"
    )

    domains = sorted({d for (d, _) in results.keys()})
    for domain in domains:
        lines.append(f"\n## `{domain}`\n")
        for (d, method), trials in sorted(results.items()):
            if d != domain:
                continue
            counter: Counter = Counter()
            for t in trials:
                for r in t["rules"]:
                    counter[r] += 1
            if not counter:
                continue
            lines.append(f"\n### Method: `{method}` "
                         f"({len(trials)} trials, "
                         f"{sum(counter.values())} total rule instances, "
                         f"{len(counter)} unique)\n")
            lines.append("| Freq | Rule |")
            lines.append("|---|---|")
            for rule, freq in counter.most_common(30):
                lines.append(f"| {freq} | `{rule}` |")
    return "\n".join(lines) + "\n"


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Summarize multi-trial experiment results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", default="experiment_results",
        help="Directory produced by run_experiments.py (default: experiment_results)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output directory for summary files (default: <input>/_summary)",
    )
    parser.add_argument(
        "--metric", default="auc_roc", choices=list(METRIC_KEYS),
        help="Primary metric to rank methods by (default: auc_roc)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output) if args.output else input_dir / "_summary"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Reading trials from: {input_dir}")
    results = collect_results(input_dir)
    if not results:
        logger.error("No trial results found.")
        sys.exit(1)

    n_total = sum(len(v) for v in results.values())
    logger.info(f"Loaded {n_total} trials across "
                f"{len({d for (d, _) in results.keys()})} domains × "
                f"{len({m for (_, m) in results.keys()})} methods")

    agg = aggregate(results)

    # ── Write outputs ──
    (output_dir / "summary.json").write_text(json.dumps(agg, indent=2))

    md = render_markdown(agg, primary_metric=args.metric)
    (output_dir / "summary_table.md").write_text(md)

    tex = render_latex(agg, primary_metric=args.metric)
    (output_dir / "summary_table.tex").write_text(tex)

    curves_csv = render_step_curves_csv(agg)
    (output_dir / "step_curves.csv").write_text(curves_csv)

    per_trial_csv = render_per_trial_csv(results)
    (output_dir / "per_trial_metrics.csv").write_text(per_trial_csv)

    ablation = render_library_ablation(agg)
    (output_dir / "library_ablation.md").write_text(ablation)

    rules_md = render_rules_report(results)
    (output_dir / "rules_by_method.md").write_text(rules_md)

    llm_md = render_llm_comparison(agg, primary_metric=args.metric)
    (output_dir / "llm_comparison.md").write_text(llm_md)

    logger.info(f"\nSummary files written to: {output_dir}")
    for f in sorted(output_dir.iterdir()):
        size_kb = f.stat().st_size / 1024
        logger.info(f"  {f.name}  ({size_kb:.1f} KB)")

    # ── Console summary ──
    print(f"\n{'═' * 70}")
    print(f"  RESULT SUMMARY  (primary metric: {args.metric})")
    print(f"{'═' * 70}")
    for domain in sorted(agg.keys()):
        print(f"\n  {domain}")
        methods = agg[domain]
        ranked = sorted(
            methods.items(),
            key=lambda x: -(x[1][args.metric]["mean"]
                            if x[1][args.metric]["mean"] is not None else -1e9),
        )
        for method, m in ranked:
            stats = m[args.metric]
            if stats["mean"] is None:
                line = f"    {method:<18s}  N/A  (n={m['n_trials']})"
            else:
                line = (f"    {method:<18s}  "
                        f"{stats['mean']:.4f} ± {stats['std']:.4f}  "
                        f"(n={stats['n']})")
            print(line)


if __name__ == "__main__":
    main()
