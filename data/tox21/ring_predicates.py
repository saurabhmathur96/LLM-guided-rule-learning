"""
Ring system predicates for Tox21 rule learning background knowledge.

Predicates computed:
  is_aromatic(mol_id)                    -- molecule contains >= 1 aromatic ring
  has_ring_size(mol_id, size)            -- molecule contains a ring of given atom count
  ring_count_geq(mol_id, k)             -- molecule has >= k rings (SSSR)
  has_fused_rings(mol_id)               -- molecule contains >= 1 fused bicyclic system
  has_heterocycle(mol_id, heteroatom)   -- molecule contains a ring with given heteroatom
"""

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, PandasTools
import pandas as pd
from typing import Iterator
from collections import defaultdict


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Ring sizes of interest
#   3, 4 : strained rings (epoxides covered in functional group predicates,
#           but cyclopropane/cyclobutane scaffolds matter for rigidity)
#   5, 6 : dominant in drug scaffolds and natural products
#   7, 8 : medium rings (macrolide-like, less common)
RING_SIZES_OF_INTEREST = [3, 4, 5, 6, 7, 8]

# Thresholds for ring_count_geq
#   1 : any ring at all
#   2 : at least bicyclic
#   3 : polycyclic (steroids have 4)
#   4 : highly polycyclic (steroids, tetracyclines)
RING_COUNT_THRESHOLDS = [1, 2, 3, 4]

# Heteroatoms tracked in heterocycle predicate
HETEROATOMS = ["N", "O", "S", "P", "Se"]


# ---------------------------------------------------------------------------
# Ring system utilities
# ---------------------------------------------------------------------------

def get_sssr(mol: Chem.Mol) -> tuple[tuple[int, ...]]:
    """
    Return the Smallest Set of Smallest Rings (SSSR) as tuples of atom indices.
    This is the standard ring basis used by RDKit descriptors.
    """
    return mol.GetRingInfo().AtomRings()


def get_ring_sizes(mol: Chem.Mol) -> list[int]:
    """Return a list of sizes (atom counts) for each ring in the SSSR."""
    return [len(ring) for ring in get_sssr(mol)]


def has_aromatic_ring(mol: Chem.Mol) -> bool:
    """True if any atom in the molecule is part of an aromatic ring."""
    return any(atom.GetIsAromatic() for atom in mol.GetAtoms())


def get_fused_ring_systems(mol: Chem.Mol) -> list[frozenset[int]]:
    """
    Identify fused ring systems: groups of rings that share at least one bond
    (i.e., two adjacent atoms both appear in two different rings).

    Returns a list of atom-index sets, one per fused system. Systems with only
    one ring are excluded — only genuinely fused (>=2 ring) systems are returned.

    Algorithm:
      1. Build a graph where nodes are ring indices (from SSSR).
      2. Two rings are adjacent if they share >= 2 atoms (a shared bond).
      3. Connected components of that graph = fused systems.
    """
    rings = get_sssr(mol)
    n = len(rings)
    if n < 2:
        return []

    # adjacency: ring i and ring j are fused if they share >= 2 atoms
    ring_sets = [set(r) for r in rings]
    adj: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if len(ring_sets[i] & ring_sets[j]) >= 2:
                adj[i].add(j)
                adj[j].add(i)

    # connected components via BFS
    visited = [False] * n
    systems: list[frozenset[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        component_rings: list[int] = []
        queue = [start]
        visited[start] = True
        while queue:
            node = queue.pop()
            component_rings.append(node)
            for nb in adj[node]:
                if not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)
        if len(component_rings) >= 2:
            # union of all atom indices in this fused system
            atom_set: set[int] = set()
            for ri in component_rings:
                atom_set |= ring_sets[ri]
            systems.append(frozenset(atom_set))

    return systems


def get_heterocycle_heteroatoms(mol: Chem.Mol) -> set[str]:
    """
    Return the set of heteroatom symbols that appear in at least one ring.
    Only considers atoms in the SSSR ring system.
    """
    ring_atom_indices: set[int] = set()
    for ring in get_sssr(mol):
        ring_atom_indices.update(ring)

    heteroatoms_found: set[str] = set()
    for idx in ring_atom_indices:
        atom = mol.GetAtomWithIdx(idx)
        symbol = atom.GetSymbol()
        if symbol != "C":
            heteroatoms_found.add(symbol)
    return heteroatoms_found


# ---------------------------------------------------------------------------
# Predicate generators
# ---------------------------------------------------------------------------

def is_aromatic(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
) -> Iterator[tuple]:
    """
    Yield (mol_id,) for every molecule containing at least one aromatic ring.

    Predicate schema:
        is_aromatic/1 :: (mol_id: str) -> bool
    """
    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        if has_aromatic_ring(mol):
            yield (row[id_col],)


def has_ring_size(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    sizes: list[int] | None = None,
) -> Iterator[tuple]:
    """
    Yield (mol_id, size) for every molecule that contains a ring of the given
    atom count.

    Predicate schema:
        has_ring_size/2 :: (mol_id: str, size: int) -> bool
    """
    if sizes is None:
        sizes = RING_SIZES_OF_INTEREST
    sizes_set = set(sizes)

    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        mol_id = row[id_col]
        for size in set(get_ring_sizes(mol)) & sizes_set:
            yield (mol_id, size)


def ring_count_geq(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    thresholds: list[int] | None = None,
) -> Iterator[tuple]:
    """
    Yield (mol_id, k) for every molecule with >= k rings in its SSSR.

    Predicate schema:
        ring_count_geq/2 :: (mol_id: str, k: int) -> bool
    """
    if thresholds is None:
        thresholds = RING_COUNT_THRESHOLDS

    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        mol_id = row[id_col]
        n_rings = len(get_sssr(mol))
        for k in thresholds:
            if n_rings >= k:
                yield (mol_id, k)


def has_fused_rings(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
) -> Iterator[tuple]:
    """
    Yield (mol_id,) for every molecule containing at least one fused
    bicyclic (or larger) ring system.

    Predicate schema:
        has_fused_rings/1 :: (mol_id: str) -> bool
    """
    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        if get_fused_ring_systems(mol):
            yield (row[id_col],)


def has_heterocycle(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    heteroatoms: list[str] | None = None,
) -> Iterator[tuple]:
    """
    Yield (mol_id, heteroatom) for every molecule containing a ring that
    incorporates the given heteroatom.

    Predicate schema:
        has_heterocycle/2 :: (mol_id: str, heteroatom: str) -> bool
    """
    if heteroatoms is None:
        heteroatoms = HETEROATOMS
    target = set(heteroatoms)

    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        mol_id = row[id_col]
        for het in get_heterocycle_heteroatoms(mol) & target:
            yield (mol_id, het)


# ---------------------------------------------------------------------------
# DataFrame builders
# ---------------------------------------------------------------------------

def build_is_aromatic_df(df, mol_col="mol", id_col="mol_id"):
    rows = list(is_aromatic(df, mol_col=mol_col, id_col=id_col))
    return pd.DataFrame(rows, columns=["mol_id"])


def build_has_ring_size_df(df, mol_col="mol", id_col="mol_id", sizes=None):
    rows = list(has_ring_size(df, mol_col=mol_col, id_col=id_col, sizes=sizes))
    return pd.DataFrame(rows, columns=["mol_id", "ring_size"])


def build_ring_count_geq_df(df, mol_col="mol", id_col="mol_id", thresholds=None):
    rows = list(ring_count_geq(df, mol_col=mol_col, id_col=id_col, thresholds=thresholds))
    return pd.DataFrame(rows, columns=["mol_id", "threshold"])


def build_has_fused_rings_df(df, mol_col="mol", id_col="mol_id"):
    rows = list(has_fused_rings(df, mol_col=mol_col, id_col=id_col))
    return pd.DataFrame(rows, columns=["mol_id"])


def build_has_heterocycle_df(df, mol_col="mol", id_col="mol_id", heteroatoms=None):
    rows = list(has_heterocycle(df, mol_col=mol_col, id_col=id_col, heteroatoms=heteroatoms))
    return pd.DataFrame(rows, columns=["mol_id", "heteroatom"])


# ---------------------------------------------------------------------------
# Helper: load Tox21 CSV
# ---------------------------------------------------------------------------

def load_tox21(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    PandasTools.AddMoleculeColumnToFrame(
        df, smilesCol="smiles", molCol="mol", includeFingerprints=False
    )
    n_failed = df["mol"].isna().sum()
    if n_failed:
        print(f"Warning: {n_failed} SMILES failed to parse and will be skipped.")
    return df


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def ring_system_summary(df: pd.DataFrame, mol_col: str = "mol") -> pd.DataFrame:
    """
    Per-molecule ring statistics: SSSR count, ring sizes present, fused system
    count, heteroatoms in rings.  Useful for sanity-checking before rule learning.
    """
    records = []
    for mol in df[mol_col].dropna():
        n_rings = len(get_sssr(mol))
        sizes = sorted(set(get_ring_sizes(mol)))
        n_fused = len(get_fused_ring_systems(mol))
        hets = sorted(get_heterocycle_heteroatoms(mol))
        aromatic = has_aromatic_ring(mol)
        records.append({
            "n_rings":        n_rings,
            "ring_sizes":     sizes,
            "n_fused_systems": n_fused,
            "ring_heteroatoms": hets,
            "is_aromatic":    aromatic,
        })
    return pd.DataFrame(records)


def predicate_prevalence(df: pd.DataFrame, mol_col: str = "mol") -> pd.Series:
    """
    Fraction of molecules satisfying each unary ring predicate.
    Quick dataset-level check to ensure predicate extensions are non-trivial.
    """
    mols = df[mol_col].dropna().tolist()
    total = len(mols)

    counts: dict[str, int] = defaultdict(int)
    for mol in mols:
        if has_aromatic_ring(mol):
            counts["is_aromatic"] += 1
        n_rings = len(get_sssr(mol))
        for k in RING_COUNT_THRESHOLDS:
            if n_rings >= k:
                counts[f"ring_count_geq_{k}"] += 1
        if get_fused_ring_systems(mol):
            counts["has_fused_rings"] += 1
        for size in set(get_ring_sizes(mol)) & set(RING_SIZES_OF_INTEREST):
            counts[f"has_ring_size_{size}"] += 1
        for het in get_heterocycle_heteroatoms(mol) & set(HETEROATOMS):
            counts[f"has_heterocycle_{het}"] += 1

    return pd.Series({k: v / total for k, v in sorted(counts.items())})


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "tox21.csv"
    print(f"Loading {path} ...")
    df = load_tox21(path)
    print(f"  {len(df)} molecules loaded.\n")

    # --- Diagnostics ---
    print("Predicate prevalence (fraction of molecules):")
    print(predicate_prevalence(df).to_string())

    # --- Build all predicate DataFrames ---
    ia  = build_is_aromatic_df(df)
    hrs = build_has_ring_size_df(df)
    rcg = build_ring_count_geq_df(df)
    hfr = build_has_fused_rings_df(df)
    hhc = build_has_heterocycle_df(df)

    print(f"\nis_aromatic:        {len(ia)} ground atoms")
    print(f"has_ring_size:      {len(hrs)} ground atoms")
    print(f"ring_count_geq:     {len(rcg)} ground atoms")
    print(f"has_fused_rings:    {len(hfr)} ground atoms")
    print(f"has_heterocycle:    {len(hhc)} ground atoms")

    # --- Sample output ---
    print("\nhas_ring_size sample:")
    print(hrs.head(10).to_string(index=False))

    print("\nhas_heterocycle sample:")
    print(hhc.head(10).to_string(index=False))

    # --- Wide feature matrix (all ring predicates combined) ---
    all_flags: list[pd.DataFrame] = []

    all_flags.append(
        ia.assign(feature="is_aromatic", present=True)[["mol_id", "feature", "present"]]
    )
    all_flags.append(
        hfr.assign(feature="has_fused_rings", present=True)[["mol_id", "feature", "present"]]
    )
    hrs2 = hrs.copy()
    hrs2["feature"] = "ring_size_" + hrs2["ring_size"].astype(str)
    hrs2["present"] = True
    all_flags.append(hrs2[["mol_id", "feature", "present"]])

    rcg2 = rcg.copy()
    rcg2["feature"] = "ring_count_geq_" + rcg2["threshold"].astype(str)
    rcg2["present"] = True
    all_flags.append(rcg2[["mol_id", "feature", "present"]])

    hhc2 = hhc.copy()
    hhc2["feature"] = "heterocycle_" + hhc2["heteroatom"]
    hhc2["present"] = True
    all_flags.append(hhc2[["mol_id", "feature", "present"]])

    wide = (
        pd.concat(all_flags, ignore_index=True)
        .pivot_table(index="mol_id", columns="feature", values="present", fill_value=False)
    )
    print(f"\nCombined ring feature matrix shape: {wide.shape}")
    print(wide.head())

    # --- Save ---
    ia.to_csv("is_aromatic.csv", index=False)
    hrs.to_csv("has_ring_size.csv", index=False)
    rcg.to_csv("ring_count_geq.csv", index=False)
    hfr.to_csv("has_fused_rings.csv", index=False)
    hhc.to_csv("has_heterocycle.csv", index=False)
    wide.to_csv("ring_features_wide.csv")
    print("\nSaved all ring predicate CSVs.")
