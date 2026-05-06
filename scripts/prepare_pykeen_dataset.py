#!/usr/bin/env python3
"""
Materialize any PyKEEN knowledge-graph dataset into GRAIL's Prolog format.

Examples:

    # Tiny dataset, learn 'commonbloc0' relation over Nations
    python scripts/prepare_pykeen_dataset.py \\
        --dataset Nations --target-relation commonbloc0

    # Kinships: learn 'term0' (one of the anonymized kin relations)
    python scripts/prepare_pykeen_dataset.py \\
        --dataset Kinships --target-relation term0 --neg-ratio 2

    # UMLS: learn 'causes'
    python scripts/prepare_pykeen_dataset.py \\
        --dataset UMLS --target-relation causes

    # FB15k237: cap background knowledge and restrict to 2-hop subgraph
    python scripts/prepare_pykeen_dataset.py \\
        --dataset FB15k237 \\
        --target-relation /people/person/nationality \\
        --max-bk-triples 50000 --subgraph-hops 2

    # OGBBioKG (large!) — subgraph-restricted drug→disease
    python scripts/prepare_pykeen_dataset.py \\
        --dataset OGBBioKG --target-relation drug-disease \\
        --max-bk-triples 200000 --subgraph-hops 1

    # Discover available relations without writing anything
    python scripts/prepare_pykeen_dataset.py --dataset Nations --list-relations
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from grail.pykeen_adapter import (
    PyKEENAdapter,
    write_config_yaml,
    _sanitize_atom,
    _patch_torch_load_for_ogb,
)
from grail.config import LLMConfig


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=getattr(logging, level.upper()),
        datefmt="%H:%M:%S",
    )


def list_relations(dataset_name: str) -> None:
    _patch_torch_load_for_ogb()
    from pykeen.datasets import get_dataset
    d = get_dataset(dataset=dataset_name)
    print(f"{dataset_name}: {d.num_entities} entities, {d.num_relations} relations")
    print(f"  train/valid/test triples: "
          f"{d.training.num_triples}/"
          f"{d.validation.num_triples if d.validation else 0}/"
          f"{d.testing.num_triples}")
    print(f"\nRelations (raw → sanitized):")
    import numpy as np
    counts = np.bincount(
        d.training.mapped_triples[:, 1].numpy(),
        minlength=d.num_relations,
    )
    pairs = sorted(d.relation_to_id.items(), key=lambda kv: -counts[kv[1]])
    for raw, rid in pairs[:50]:
        print(f"  {raw:40s} → {_sanitize_atom(raw):40s}  "
              f"(train triples: {counts[rid]})")
    if len(pairs) > 50:
        print(f"  … ({len(pairs) - 50} more)")


def rank_relations(dataset_name: str, min_pos: int, top_k: int, workers: int = 1) -> None:
    """Score all relations by learnability and print a ranked table."""
    from grail.pykeen_adapter import PyKEENAdapter
    logging.getLogger().setLevel(logging.WARNING)  # suppress noise during scoring

    # target_relation=None → load-only mode, skips target resolution
    adapter = PyKEENAdapter(dataset_name=dataset_name, target_relation=None)
    adapter.load()

    rows = adapter.rank_relations(min_pos=min_pos, top_k=top_k, workers=workers)
    if not rows:
        print(f"No relations with ≥{min_pos} training positives found.")
        return

    # Column widths
    rel_w = max(len(r["relation"]) for r in rows)
    raw_w = max(len(r["relation_raw"]) for r in rows)
    rel_w = max(rel_w, 12)
    raw_w = max(raw_w, 12)

    header = (
        f"{'relation':<{rel_w}}  {'raw':<{raw_w}}  "
        f"{'n_pos':>6}  {'h_cov':>5}  {'t_cov':>5}  "
        f"{'p2':>5}  {'learn':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['relation']:<{rel_w}}  {r['relation_raw']:<{raw_w}}  "
            f"{r['n_pos']:>6}  {r['head_bk_coverage']:>5.2f}  "
            f"{r['tail_bk_coverage']:>5.2f}  "
            f"{r['path2_coverage']:>5.2f}  {r['learnability']:>5.3f}"
        )
    print()
    print("Columns: n_pos=training positives | h_cov/t_cov=head/tail BK coverage | "
          "p2=2-hop path coverage | learn=composite learnability score")


def main():
    ap = argparse.ArgumentParser(
        description="Materialize a PyKEEN dataset for GRAIL.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--dataset", required=True,
                    help="PyKEEN dataset class name (e.g. Nations, UMLS, OGBBioKG)")
    ap.add_argument("--target-relation", default=None,
                    help="Raw relation name to treat as the target predicate")
    ap.add_argument("--neg-ratio", type=int, default=2,
                    help="Number of negative examples per positive (default: 2)")
    ap.add_argument("--max-bk-triples", type=int, default=None,
                    help="Cap on background-knowledge triples per split")
    ap.add_argument("--subgraph-hops", type=int, default=0,
                    help="If >0, restrict BK to a BFS subgraph of this radius "
                         "around example entities")
    ap.add_argument("--max-mode-relations", type=int, default=100,
                    help="Cap on relations included in modes.pl (default: 100)")
    ap.add_argument("--min-mode-support", type=int, default=1,
                    help="Minimum BK triples to keep a relation in modes.pl "
                         "(default: 1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", default=None,
                    help="Output directory "
                         "(default: data/<dataset>_<target>)")
    ap.add_argument("--config-path", default=None,
                    help="Where to write the auto-generated GRAIL config "
                         "(default: configs/<dataset>_<target>.yaml)")
    ap.add_argument("--list-relations", action="store_true",
                    help="List relations in the dataset and exit")
    ap.add_argument("--rank-relations", action="store_true",
                    help="Score all relations by learnability and print a ranked table, then exit")
    ap.add_argument("--min-pos", type=int, default=10,
                    help="Minimum training positives to include in --rank-relations (default: 10)")
    ap.add_argument("--top-k", type=int, default=30,
                    help="Number of top relations to show in --rank-relations (default: 30)")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel workers for --rank-relations scoring (default: 1)")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--llm-modes", action="store_true",
                    help="Use an LLM to draft modes.pl (expert-guided)")
    ap.add_argument("--llm-provider", default="gemini",
                    help="LLM provider for mode drafting (default: gemini)")
    ap.add_argument("--llm-model", default="gemini-2.5-flash",
                    help="LLM model for mode drafting")
    ap.add_argument("--llm-temperature", type=float, default=0.2,
                    help="LLM temperature for mode drafting (default: 0.2)")
    ap.add_argument("--llm-api-key-file", default="key.txt",
                    help="API key file for mode drafting (default: key.txt)")
    ap.add_argument("--llm-mode-prompt", default="mode_prompt_template.txt",
                    help="Prompt template for LLM mode drafting")
    ap.add_argument("--llm-prompt-log-dir", default=None,
                    help="Optional directory to log LLM prompts")
    args = ap.parse_args()

    setup_logging(args.log_level)

    if args.list_relations:
        list_relations(args.dataset)
        return

    if args.rank_relations:
        rank_relations(args.dataset, min_pos=args.min_pos, top_k=args.top_k, workers=args.workers)
        return

    if not args.target_relation:
        ap.error("--target-relation is required (or use --list-relations)")

    slug = f"{args.dataset.lower()}_{_sanitize_atom(args.target_relation)}"
    out_root = Path(args.out_root) if args.out_root else Path("data") / slug
    config_path = (
        Path(args.config_path) if args.config_path
        else Path("configs") / f"{slug}.yaml"
    )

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
        llm_prompt_log_dir = Path(args.llm_prompt_log_dir) if args.llm_prompt_log_dir else None

    adapter = PyKEENAdapter(
        dataset_name=args.dataset,
        target_relation=args.target_relation,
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
    stats = adapter.write(out_root)
    write_config_yaml(
        config_path=config_path,
        dataset_name=args.dataset,
        out_root=out_root,
        target_sanitized=stats["target"],
    )

    print()
    print(f"✓ Dataset written to:  {out_root}")
    print(f"✓ Config written to:   {config_path}")
    print(f"  train: {stats['train']['pos']} pos / {stats['train']['neg']} neg / "
          f"{stats['train']['bk']} bk")
    print(f"  test:  {stats['test']['pos']} pos / {stats['test']['neg']} neg / "
          f"{stats['test']['bk']} bk")
    print()
    print("Next steps:")
    print(f"  python scripts/setup_dataset.py --config {config_path}")
    print(f"  python scripts/train.py --config {config_path} --iterations 15 --eval")


if __name__ == "__main__":
    main()
