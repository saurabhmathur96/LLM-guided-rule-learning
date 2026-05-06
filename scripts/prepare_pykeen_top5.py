#!/usr/bin/env python3
"""
Auto-materialize PyKEEN datasets for the top-k relations by learnability.

Relations are ranked by the composite learnability score (tail BK coverage,
head BK coverage, 2-hop path coverage) rather than raw training frequency.
Filtering by --min-learnability and --min-pos prevents leaf-node and
data-sparse relations from being selected.

Example:
  python scripts/prepare_pykeen_top5.py --dataset OGBBioKG --top-k 5 \
    --max-bk-triples 200000 --subgraph-hops 1 --min-learnability 0.5

  # Parallel scoring for large datasets with many relations:
  python scripts/prepare_pykeen_top5.py --dataset FB15k237 --top-k 10 \
    --workers 8 --min-learnability 0.4
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from grail.config import LLMConfig
from grail.pykeen_adapter import PyKEENAdapter, write_config_yaml, _patch_torch_load_for_ogb


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=getattr(logging, level.upper()),
        datefmt="%H:%M:%S",
    )


def main():
    ap = argparse.ArgumentParser(
        description="Prepare PyKEEN datasets for the top-k relations by learnability.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--dataset", required=True,
                    help="PyKEEN dataset class name (e.g. Nations, UMLS, OGBBioKG)")
    ap.add_argument("--top-k", type=int, default=5,
                    help="Number of top relations to materialize (default: 5)")
    ap.add_argument("--min-pos", type=int, default=10,
                    help="Minimum training positives for a relation to be considered "
                         "(default: 10)")
    ap.add_argument("--min-learnability", type=float, default=0.0,
                    help="Minimum learnability score [0,1] to include a relation "
                         "(default: 0.0 — no filter). Set to e.g. 0.5 to skip "
                         "leaf-node and poorly-connected relations.")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel threads for learnability scoring (default: 1)")
    ap.add_argument("--neg-ratio", type=int, default=2,
                    help="Number of negative examples per positive (default: 2)")
    ap.add_argument("--max-bk-triples", type=int, default=None,
                    help="Cap on background-knowledge triples per split")
    ap.add_argument("--subgraph-hops", type=int, default=0,
                    help="If >0, restrict BK to a BFS subgraph of this radius "
                         "around example entities")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", default="data",
                    help="Root directory for generated datasets (default: data)")
    ap.add_argument("--config-dir", default="configs",
                    help="Directory for generated configs (default: configs)")
    ap.add_argument("--max-mode-relations", type=int, default=100,
                    help="Cap on relations included in modes.pl (default: 100)")
    ap.add_argument("--min-mode-support", type=int, default=1,
                    help="Minimum BK triples to keep a relation in modes.pl "
                         "(default: 1)")
    ap.add_argument("--llm-modes", action="store_true",
                    help="Use an LLM to draft modes.pl (expert-guided)")
    ap.add_argument("--llm-provider", default="gemini")
    ap.add_argument("--llm-model", default="gemini-2.5-flash")
    ap.add_argument("--llm-temperature", type=float, default=0.2)
    ap.add_argument("--llm-api-key-file", default="key.txt")
    ap.add_argument("--llm-mode-prompt", default="mode_prompt_template.txt")
    ap.add_argument("--llm-prompt-log-dir", default=None)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger("prepare_pykeen_top5")

    # ── Step 1: rank all relations by learnability ─────────────────────
    _patch_torch_load_for_ogb()
    scoring_adapter = PyKEENAdapter(
        dataset_name=args.dataset,
        target_relation=None,   # scoring-only mode
        seed=args.seed,
    )
    scoring_adapter.load()

    logger.info("Ranking relations by learnability (workers=%d)…", args.workers)
    ranked = scoring_adapter.rank_relations(
        min_pos=args.min_pos,
        top_k=None,             # filter by learnability first, then take top-k
        workers=args.workers,
    )

    # Apply learnability filter then take top-k
    filtered = [r for r in ranked if r["learnability"] >= args.min_learnability]
    selected = filtered[: args.top_k]

    if not selected:
        logger.error(
            "No relations pass min_pos=%d and min_learnability=%.2f. "
            "Try lowering --min-learnability or --min-pos.",
            args.min_pos, args.min_learnability,
        )
        sys.exit(1)

    logger.info(
        "Selected %d/%d relations (min_learnability=%.2f, min_pos=%d):",
        len(selected), len(ranked), args.min_learnability, args.min_pos,
    )
    for r in selected:
        logger.info(
            "  %-40s  n_pos=%-6d  t_cov=%.2f  p2=%.2f  learn=%.3f",
            r["relation_raw"], r["n_pos"],
            r["tail_bk_coverage"], r["path2_coverage"], r["learnability"],
        )

    # ── Step 2: materialize each selected relation ─────────────────────
    llm_config = None
    llm_prompt_log_dir = None
    if args.llm_modes:
        llm_config = LLMConfig(
            provider=args.llm_provider,
            model=args.llm_model,
            temperature=args.llm_temperature,
            api_key_file=args.llm_api_key_file,
            prompt_template_file="prompt_template.txt",
            library_prompt_template_file="lib_prompt_template.txt",
        )
        llm_prompt_log_dir = (
            Path(args.llm_prompt_log_dir) if args.llm_prompt_log_dir else None
        )

    out_root  = Path(args.out_root)
    config_dir = Path(args.config_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    for row in selected:
        raw      = row["relation_raw"]
        rel_slug = row["relation"]
        slug     = f"{args.dataset.lower()}_{rel_slug}"
        out_dir  = out_root / slug
        cfg_path = config_dir / f"{slug}.yaml"

        logger.info("→ materialising '%s' → %s", raw, out_dir)
        adapter = PyKEENAdapter(
            dataset_name=args.dataset,
            target_relation=raw,
            neg_ratio=args.neg_ratio,
            max_bk_triples=args.max_bk_triples,
            subgraph_hops=args.subgraph_hops,
            seed=args.seed,
            max_mode_relations=args.max_mode_relations,
            min_mode_support=args.min_mode_support,
            llm_config=llm_config,
            llm_mode_prompt=args.llm_mode_prompt,
            llm_prompt_log_dir=llm_prompt_log_dir,
        )
        # Reuse the already-loaded dataset to avoid a second pykeen load
        adapter._dataset       = scoring_adapter._dataset
        adapter._entity_names  = scoring_adapter._entity_names
        adapter._relation_names = scoring_adapter._relation_names
        adapter._entity_types  = scoring_adapter._entity_types
        # Resolve target relation id from the shared dataset
        d = adapter._dataset
        if raw in d.relation_to_id:
            adapter._target_rel_id = d.relation_to_id[raw]
        else:
            from grail.pykeen_adapter import _sanitize_atom
            inv = {v: k for k, v in adapter._relation_names.items()}
            adapter._target_rel_id = inv[_sanitize_atom(raw)]

        stats = adapter.write(out_dir)
        write_config_yaml(
            config_path=cfg_path,
            dataset_name=args.dataset,
            out_root=out_dir,
            target_sanitized=stats["target"],
        )
        logger.info("  ✓ data:   %s", out_dir)
        logger.info("  ✓ config: %s", cfg_path)


if __name__ == "__main__":
    main()
