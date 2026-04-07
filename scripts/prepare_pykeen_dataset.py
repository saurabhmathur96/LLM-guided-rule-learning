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
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", default=None,
                    help="Output directory "
                         "(default: data/<dataset>_<target>)")
    ap.add_argument("--config-path", default=None,
                    help="Where to write the auto-generated GRAIL config "
                         "(default: configs/<dataset>_<target>.yaml)")
    ap.add_argument("--list-relations", action="store_true",
                    help="List relations in the dataset and exit")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    setup_logging(args.log_level)

    if args.list_relations:
        list_relations(args.dataset)
        return

    if not args.target_relation:
        ap.error("--target-relation is required (or use --list-relations)")

    slug = f"{args.dataset.lower()}_{_sanitize_atom(args.target_relation)}"
    out_root = Path(args.out_root) if args.out_root else Path("data") / slug
    config_path = (
        Path(args.config_path) if args.config_path
        else Path("configs") / f"{slug}.yaml"
    )

    adapter = PyKEENAdapter(
        dataset_name=args.dataset,
        target_relation=args.target_relation,
        neg_ratio=args.neg_ratio,
        max_bk_triples=args.max_bk_triples,
        subgraph_hops=args.subgraph_hops,
        seed=args.seed,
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
