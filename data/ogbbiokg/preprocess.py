"""
biokg_rule_dirs.py
------------------
Generates a per-target directory structure for rule learning on OGB-BioKG,
matching the layout of the Tox21/Aleph output:

    output/<target>/
        config.json
        train/
            desc.txt
            bk.pl          -- background triples for train split (non-DDI relations)
            pos.pl          -- positive examples (target relation, train split)
            neg.pl          -- negative examples (sampled drug pairs, train split)
            modes.pl        -- Aleph mode declarations with target-specific modeh
        test/
            desc.txt
            bk.pl          -- background triples for test split
            pos.pl          -- positive examples (test split)
            neg.pl          -- negative examples (test split)

drug_drug_struct_sim is excluded (computed property, not a biological relation).

Usage:
    python biokg_rule_dirs.py [--out OUTPUT_DIR] [--neg-ratio N] [--seed S]
    python biokg_rule_dirs.py --out output --neg-ratio 1 --seed 0
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

# PyTorch 2.6 changed the default of weights_only from False to True, which
# breaks OGB's torch.load calls on pre-processed graph files. Patch before
# any pykeen/ogb import touches torch.load.
import torch
if getattr(torch.load, "__name__", None) != "_patched_load":
    _orig_load = torch.load
    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)
    _patched_load.__name__ = "_patched_load"
    torch.load = _patched_load

from pykeen.datasets import OGBBioKG


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STRUCT_SIM = "drug-drug_struct_sim"
DDI_PREFIX = "drug-drug_"

TARGET_FULL_NAMES = {
    "drug-drug_respiratory_system_disease":               "Drug-Drug: Respiratory System Disease",
    "drug-drug_cardiovascular_system_disease":            "Drug-Drug: Cardiovascular System Disease",
    "drug-drug_nervous_system_disease":                   "Drug-Drug: Nervous System Disease",
    "drug-drug_gastrointestinal_system_disease":          "Drug-Drug: Gastrointestinal System Disease",
    "drug-drug_hematopoietic_system_disease":             "Drug-Drug: Hematopoietic System Disease",
    "drug-drug_acquired_metabolic_disease":               "Drug-Drug: Acquired Metabolic Disease",
    "drug-drug_urinary_system_disease":                   "Drug-Drug: Urinary System Disease",
    "drug-drug_integumentary_system_disease":             "Drug-Drug: Integumentary System Disease",
    "drug-drug_musculoskeletal_system_disease":           "Drug-Drug: Musculoskeletal System Disease",
    "drug-drug_endocrine_system_disease":                 "Drug-Drug: Endocrine System Disease",
    "drug-drug_cancer":                                   "Drug-Drug: Cancer",
    "drug-drug_viral_infectious_disease":                 "Drug-Drug: Viral Infectious Disease",
    "drug-drug_fungal_infectious_disease":                "Drug-Drug: Fungal Infectious Disease",
    "drug-drug_immune_system_disease":                    "Drug-Drug: Immune System Disease",
    "drug-drug_inherited_metabolic_disorder":             "Drug-Drug: Inherited Metabolic Disorder",
    "drug-drug_cognitive_disorder":                       "Drug-Drug: Cognitive Disorder",
    "drug-drug_benign_neoplasm":                          "Drug-Drug: Benign Neoplasm",
    "drug-drug_sleep_disorder":                           "Drug-Drug: Sleep Disorder",
    "drug-drug_reproductive_system_disease":              "Drug-Drug: Reproductive System Disease",
    "drug-drug_developmental_disorder_of_mental_health":  "Drug-Drug: Developmental Disorder of Mental Health",
    "drug-drug_bacterial_infectious_disease":             "Drug-Drug: Bacterial Infectious Disease",
    "drug-drug_irritable_bowel_syndrome":                 "Drug-Drug: Irritable Bowel Syndrome",
    "drug-drug_thoracic_disease":                         "Drug-Drug: Thoracic Disease",
    "drug-drug_substance-related_disorder":               "Drug-Drug: Substance-Related Disorder",
    "drug-drug_hematopoietic_system_diseases":            "Drug-Drug: Hematopoietic System Diseases",
    "drug-drug_pre-malignant_neoplasm":                   "Drug-Drug: Pre-Malignant Neoplasm",
    "drug-drug_psoriatic_arthritis":                      "Drug-Drug: Psoriatic Arthritis",
    "drug-drug_sexual_disorder":                          "Drug-Drug: Sexual Disorder",
    "drug-drug_personality_disorder":                     "Drug-Drug: Personality Disorder",
    "drug-drug_parasitic_infectious_disease":             "Drug-Drug: Parasitic Infectious Disease",
    "drug-drug_chromosomal_disease":                      "Drug-Drug: Chromosomal Disease",
    "drug-drug_monogenic_disease":                        "Drug-Drug: Monogenic Disease",
    "drug-drug_somatoform_disorder":                      "Drug-Drug: Somatoform Disorder",
    # Relations present in data but not in the original modes file
    "drug-drug_cryptorchidism":                           "Drug-Drug: Cryptorchidism",
    "drug-drug_hypospadias":                              "Drug-Drug: Hypospadias",
    "drug-drug_orofacial_cleft":                          "Drug-Drug: Orofacial Cleft",
    "drug-drug_polycystic_ovary_syndrome":                "Drug-Drug: Polycystic Ovary Syndrome",
}

DESC_TEMPLATE = """\
Target: {target}(drug_a, drug_b)
  Co-administration of drug_a and drug_b is associated with adverse effects
  in the disease category: {full_name}.

Background:

  protein_protein_reaction(protein_a, protein_b)
    Protein_a and protein_b participate in a shared biochemical reaction.

  protein_protein_binding(protein_a, protein_b)
    Protein_a physically binds to protein_b.

  protein_protein_activation(protein_a, protein_b)
    Protein_a activates protein_b (increases its activity or expression).

  protein_protein_inhibition(protein_a, protein_b)
    Protein_a inhibits protein_b (decreases its activity or expression).

  protein_protein_catalysis(protein_a, protein_b)
    Protein_a catalyses a reaction involving protein_b.

  protein_protein_ptmod(protein_a, protein_b)
    Protein_a post-translationally modifies protein_b (e.g. phosphorylation,
    ubiquitination, acetylation).

  protein_protein_expression(protein_a, protein_b)
    Protein_a regulates the expression of protein_b.

  protein_function(protein, function)
    The protein is annotated with the given Gene Ontology (GO) term.
    Function identifiers are GO accessions, e.g. 'function:go:0003674'.

  function_function(function_a, function_b)
    Two GO terms are related (e.g. by is-a or part-of in the GO hierarchy).

  drug_protein(drug, protein)
    The drug targets, binds to, or otherwise interacts with the protein.

  drug_disease(drug, disease)
    The drug is indicated for, or associated with, the disease.

  drug_sideeffect(drug, sideeffect)
    The drug is known to cause the given side effect when administered alone.

  disease_protein(disease, protein)
    The disease is associated with or caused by dysfunction of the protein.
"""


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def triples_factory_to_df(tf) -> pd.DataFrame:
    arr = tf.label_triples(tf.mapped_triples)   # numpy array (N, 3)
    return pd.DataFrame(arr, columns=["head", "relation", "tail"])


def write_tsv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False, header=False)


def filter_modes(modes_text: str, present_functors: set[str]) -> str:
    """
    Drop any modeb or determination line whose predicate name is not in
    present_functors. Lines not containing a predicate reference (comments,
    modeh, set directives, blank lines) are kept unchanged.
    """
    import re
    # Matches the functor name in modeb and determination lines
    modeb_pat       = re.compile(r":-\s*modeb\s*\(\s*\d+\s*,\s*([a-z_][a-z0-9_]*)\s*\(")
    determination_pat = re.compile(r":-\s*determination\s*\([^,]+,\s*([a-z_][a-z0-9_]*)/")

    kept = []
    for line in modes_text.splitlines(keepends=True):
        m = modeb_pat.search(line) or determination_pat.search(line)
        if m and m.group(1) not in present_functors:
            continue
        kept.append(line)
    return "".join(kept)


def dynamic_declarations(df: pd.DataFrame) -> list[str]:
    """Return :- dynamic declarations for every distinct relation in df."""
    functors = sorted({to_functor(r) for r in df["relation"].unique()})
    return [f":- dynamic {f}/2." for f in functors]


def write_bk_pl(path: Path, header: str, lines: list[str], dynamic_functors: list[str]):
    """Write a bk.pl with :- dynamic declarations before the facts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(header.rstrip() + "\n\n")
        for fa in dynamic_functors:
            f.write(f"{fa}")
        f.write("\n")
        f.write("\n".join(lines) + "\n")


def write_pl(path: Path, header: str, lines: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(header.rstrip() + "\n\n")
        f.write("\n".join(lines) + "\n")


def to_functor(s: str) -> str:
    """Convert a relation name to a valid unquoted Prolog functor."""
    return s.lower().replace("-", "_").replace(" ", "_")


def prolog_atom(s: str) -> str:
    """Convert an entity string to a valid Prolog atom, quoting if necessary."""
    import re
    s = s.lower().replace(" ", "_")
    if not re.match(r"^[a-z][a-z0-9_]*$", s):
        s = "'" + s.replace("'", "''") + "'"
    return s


def example_facts(pairs: list[tuple[str, str]], functor: str) -> list[str]:
    return [f"{functor}({prolog_atom(h)}, {prolog_atom(t)})." for h, t in pairs]


def background_facts(df: pd.DataFrame) -> list[str]:
    """Convert a triples dataframe to Prolog facts: relation(head, tail)."""
    lines = []
    for _, row in df.iterrows():
        rel  = to_functor(row["relation"])
        head = prolog_atom(row["head"])
        tail = prolog_atom(row["tail"])
        lines.append(f"{rel}({head}, {tail}).")
    return lines


# ---------------------------------------------------------------------------
# Negative sampling
# ---------------------------------------------------------------------------

def sample_negatives(
    drug_ids: list[str],
    forbidden_pairs: set[tuple[str, str]],
    n: int,
    rng: random.Random,
) -> list[tuple[str, str]]:
    """Sample drug pairs absent from any DDI relation."""
    drugs = list(drug_ids)
    seen  = set(forbidden_pairs)
    rows  = []
    max_attempts = n * 100

    for _ in range(max_attempts):
        if len(rows) >= n:
            break
        a, b = rng.sample(drugs, 2)
        pair = (min(a, b), max(a, b))
        if pair not in seen:
            rows.append((a, b))
            seen.add(pair)

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(out_dir: Path, modes_src: Path, neg_ratio: int, seed: int, bk_sample: int | None):
    rng = random.Random(seed)
    np.random.seed(seed)

    modes_body = modes_src.read_text()

    print("Loading OGB-BioKG via pykeen …")
    dataset = OGBBioKG()

    train_df = triples_factory_to_df(dataset.training)
    valid_df = triples_factory_to_df(dataset.validation)
    test_df  = triples_factory_to_df(dataset.testing)

    all_df = pd.concat([train_df, valid_df, test_df], ignore_index=True)

    print("All relation names found in dataset:")
    for r in sorted(all_df["relation"].unique()):
        print(f"  {r!r}")
    print()

    ddi_relations = {
        r for r in all_df["relation"].unique()
        if r.startswith(DDI_PREFIX) and r != STRUCT_SIM
    }

    # Background: non-DDI triples only (train split)
    background_df = train_df[~train_df["relation"].str.startswith(DDI_PREFIX)]

    # Dynamic declarations cover every relation present in the background,
    # so Aleph never throws existence_error for a predicate absent from a
    # particular split's neighbourhood sample.
    bg_dynamic = dynamic_declarations(background_df)

    # Build adjacency index over background for fast neighbourhood lookup.
    # Maps entity -> list of (relation, neighbour, orig_head, orig_tail).
    from collections import defaultdict
    bg_index: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    for row in background_df.itertuples(index=False):
        bg_index[row.head].append((row.relation, row.tail, row.head, row.tail))
        bg_index[row.tail].append((row.relation, row.head, row.head, row.tail))

    def subgraph_by_hop(seed_entities: set[str], hops: int) -> list[pd.DataFrame]:
        """
        Return one DataFrame per hop layer (1-indexed).
        Layer k contains triples whose nearest seed entity is exactly k hops away.
        All triples are in original direction.
        """
        frontier = set(seed_entities)
        visited_entities: set[str] = set(seed_entities)
        layers: list[pd.DataFrame] = []

        for _ in range(hops):
            next_frontier: set[str] = set()
            layer: set[tuple[str, str, str]] = set()
            for entity in frontier:
                for rel, neighbour, orig_h, orig_t in bg_index.get(entity, []):
                    layer.add((orig_h, rel, orig_t))
                    if neighbour not in visited_entities:
                        visited_entities.add(neighbour)
                        next_frontier.add(neighbour)
            if layer:
                layers.append(pd.DataFrame(list(layer), columns=["head", "relation", "tail"]))
            else:
                layers.append(pd.DataFrame(columns=["head", "relation", "tail"]))
            frontier = next_frontier

        return layers

    def sample_background(layers: list[pd.DataFrame], bk_sample: int | None,
                          seed: int) -> pd.DataFrame:
        """
        Combine hop layers with two-stage sampling:
          1. Hop 1 (direct neighbourhood) is kept in full.
          2. Remaining budget is distributed across hops 2+ by stratified
             sampling: each relation type gets facts proportional to its
             share in that layer, so no predicate is starved.
        If bk_sample is None, return all facts.
        """
        if not layers:
            return pd.DataFrame(columns=["head", "relation", "tail"])

        hop1 = layers[0]
        distal = layers[1:] if len(layers) > 1 else []

        if bk_sample is None:
            parts = [hop1] + distal
            return pd.concat(parts, ignore_index=True).drop_duplicates()

        # Always keep hop-1 facts; they are the most informative.
        kept = hop1.copy()
        remaining = bk_sample - len(kept)

        if remaining > 0 and distal:
            distal_df = pd.concat(distal, ignore_index=True).drop_duplicates()
            # Remove anything already in hop1 (a triple can appear in multiple layers)
            hop1_set = set(map(tuple, hop1.itertuples(index=False)))
            mask = ~distal_df.apply(tuple, axis=1).isin(hop1_set)
            distal_df = distal_df[mask]

            if len(distal_df) <= remaining:
                kept = pd.concat([kept, distal_df], ignore_index=True)
            else:
                # Stratified sample: allocate budget proportional to each
                # relation type's share in the distal layer.
                rel_counts = distal_df["relation"].value_counts()
                total = len(distal_df)
                sampled_parts = [kept]
                for rel_name, count in rel_counts.items():
                    quota = max(1, round(remaining * count / total))
                    rel_rows = distal_df[distal_df["relation"] == rel_name]
                    n = min(quota, len(rel_rows))
                    sampled_parts.append(
                        rel_rows.sample(n=n, random_state=seed)
                    )
                kept = pd.concat(sampled_parts, ignore_index=True).drop_duplicates()
                # Trim if over budget due to rounding
                if len(kept) > bk_sample:
                    kept = kept.sample(n=bk_sample, random_state=seed)

        return kept

    # All known positive drug pairs across every DDI relation
    all_ddi = all_df[all_df["relation"].isin(ddi_relations)]
    all_positive_pairs: set[tuple[str, str]] = {
        (min(r.head, r.tail), max(r.head, r.tail))
        for r in all_ddi.itertuples()
    }
    drug_entities = list(set(all_ddi["head"]) | set(all_ddi["tail"]))

    print(f"  {len(ddi_relations)} DDI targets | "
          f"{len(drug_entities):,} drugs | "
          f"{len(background_df):,} background triples\n")

    for rel in sorted(ddi_relations):
        functor  = to_functor(rel)
        full_name = TARGET_FULL_NAMES.get(rel, rel)
        target_dir = out_dir / functor
        target_dir.mkdir(parents=True, exist_ok=True)

        # config.json at target level
        config = {"target": f"{functor}(A, B)", "sample_size": 10}
        (target_dir / "config.json").write_text(json.dumps(config, indent=4) + "\n")

        # Collect positives per split
        pos_train = [(r.head, r.tail) for r in train_df[train_df["relation"] == rel].itertuples()]
        pos_test  = [(r.head, r.tail) for r in test_df[test_df["relation"] == rel].itertuples()]

        # Sample negatives proportional to positives in each split
        neg_train = sample_negatives(drug_entities, all_positive_pairs,
                                     len(pos_train) * neg_ratio, rng)
        neg_test  = sample_negatives(drug_entities, all_positive_pairs,
                                     len(pos_test) * neg_ratio, rng)

        # desc.txt at target level
        desc_text = DESC_TEMPLATE.format(target=rel, full_name=full_name)
        (target_dir / "desc.txt").write_text(desc_text)

        for split, pos, neg in [("train", pos_train, neg_train),
                                 ("test",  pos_test,  neg_test)]:
            base = target_dir / split
            base.mkdir(parents=True, exist_ok=True)

            # Background: 3-hop neighbourhood of positive-example drugs.
            # Hop 1 (direct neighbours) kept in full; hops 2-3 sampled
            # stratified by relation type so no predicate is starved.
            seed_drugs = {d for pair in pos for d in pair}
            layers = subgraph_by_hop(seed_drugs, hops=2)
            split_bg = sample_background(layers, bk_sample, seed)
            bk_lines = background_facts(split_bg)
            n_total = sum(len(l) for l in layers)
            write_bk_pl(base / "bk.pl",
                        f"% OGB-BioKG background: 3-hop neighbourhood of {len(seed_drugs)} drugs "
                        f"({n_total:,} total, {len(bk_lines):,} kept). See ../desc.txt.",
                        bk_lines, bg_dynamic)

            write_pl(base / "pos.pl",
                     f"% Positive examples — {rel} | {split}",
                     example_facts(pos, functor))
            write_pl(base / "neg.pl",
                     f"% Negative examples — {rel} | {split}",
                     example_facts(neg, functor))

            if split == "train":
                present = {to_functor(r) for r in split_bg["relation"].unique()}
                filtered = filter_modes(modes_body.format(target=functor), present)
                (base / "modes.pl").write_text(filtered)

            print(f"  {functor}/{split}  drugs={len(seed_drugs)}  "
                  f"bk={len(bk_lines):,}  pos={len(pos)}  neg={len(neg)}")

    print(f"\nDone. Files under {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",       default="output",   type=Path)
    parser.add_argument("--modes",     default="modes.pl", type=Path,
                        help="Path to modes template file (with {target} placeholder)")
    parser.add_argument("--neg-ratio",  default=1,    type=int)
    parser.add_argument("--seed",       default=0,    type=int)
    parser.add_argument("--bk-sample",  default=250_000, type=int,
                        help="If set, randomly sample at most N background facts per split "
                             "after the neighbourhood filter (default: no sampling)")
    args = parser.parse_args()
    main(args.out, args.modes, args.neg_ratio, args.seed, args.bk_sample)