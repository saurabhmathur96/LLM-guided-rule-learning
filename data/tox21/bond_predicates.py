"""
Bond-level predicates for Tox21 rule learning background knowledge.

Predicates computed:
  has_bond_type(mol_id, bond_type)         -- molecule contains >= 1 bond of given type
  rotatable_bond_count_geq(mol_id, k)      -- molecule has >= k rotatable bonds
  has_rotatable_bond(mol_id)               -- convenience: rotatable_bond_count_geq(mol_id, 1)
"""

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, PandasTools
from rdkit.Chem.rdchem import BondType
import pandas as pd
from typing import Iterator


# ---------------------------------------------------------------------------
# Bond type vocabulary
# ---------------------------------------------------------------------------

# RDKit BondType → canonical string label used in predicate ground atoms
BOND_TYPE_MAP: dict[BondType, str] = {
    BondType.SINGLE:    "single",
    BondType.DOUBLE:    "double",
    BondType.TRIPLE:    "triple",
    BondType.AROMATIC:  "aromatic",
}

# Thresholds for rotatable_bond_count_geq — biologically motivated:
#   3  : minimal flexibility (rigid scaffold)
#   5  : Lipinski upper bound for oral bioavailability
#   7  : moderately flexible
#   10 : highly flexible / linear chain
ROTATABLE_BOND_THRESHOLDS = [1, 3, 5, 7, 10]


# ---------------------------------------------------------------------------
# Core bond utilities
# ---------------------------------------------------------------------------

def get_bond_types_present(mol: Chem.Mol) -> set[str]:
    """Return the set of bond type labels present in the molecule."""
    present = set()
    for bond in mol.GetBonds():
        label = BOND_TYPE_MAP.get(bond.GetBondType())
        if label is not None:
            present.add(label)
    return present


def get_rotatable_bond_count(mol: Chem.Mol) -> int:
    """
    Count rotatable bonds using RDKit's standard definition:
    non-terminal, non-ring single bonds, excluding amide C-N bonds.
    Matches the Lipinski/Veber flexibility metric.
    """
    return rdMolDescriptors.CalcNumRotatableBonds(mol)


# ---------------------------------------------------------------------------
# Predicate generators — yield (mol_id, ...) tuples
# ---------------------------------------------------------------------------

def has_bond_type(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    bond_types: list[str] | None = None,
) -> Iterator[tuple]:
    """
    Yield (mol_id, bond_type) for every molecule that contains at least one
    bond of the given type.

    Predicate schema:
        has_bond_type/2 :: (mol_id: str, bond_type: str) -> bool
        bond_type in {"single", "double", "triple", "aromatic"}
    """
    if bond_types is None:
        bond_types = list(BOND_TYPE_MAP.values())
    target_types = set(bond_types)

    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        mol_id = row[id_col]
        for bond_type in get_bond_types_present(mol) & target_types:
            yield (mol_id, bond_type)


def rotatable_bond_count_geq(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    thresholds: list[int] | None = None,
) -> Iterator[tuple]:
    """
    Yield (mol_id, k) for every (molecule, threshold k) where the molecule
    has >= k rotatable bonds.

    Predicate schema:
        rotatable_bond_count_geq/2 :: (mol_id: str, k: int) -> bool
    """
    if thresholds is None:
        thresholds = ROTATABLE_BOND_THRESHOLDS

    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        mol_id = row[id_col]
        n_rot = get_rotatable_bond_count(mol)
        for k in thresholds:
            if n_rot >= k:
                yield (mol_id, k)


def has_rotatable_bond(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
) -> Iterator[tuple]:
    """
    Convenience predicate: yield (mol_id,) for every molecule with >= 1
    rotatable bond. Equivalent to rotatable_bond_count_geq at threshold 1.

    Predicate schema:
        has_rotatable_bond/1 :: (mol_id: str) -> bool
    """
    for mol_id, k in rotatable_bond_count_geq(df, mol_col=mol_col, id_col=id_col, thresholds=[1]):
        yield (mol_id,)


# ---------------------------------------------------------------------------
# DataFrame builders
# ---------------------------------------------------------------------------

def build_has_bond_type_df(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    bond_types: list[str] | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of all true has_bond_type ground atoms."""
    rows = list(has_bond_type(df, mol_col=mol_col, id_col=id_col, bond_types=bond_types))
    return pd.DataFrame(rows, columns=["mol_id", "bond_type"])


def build_rotatable_bond_count_geq_df(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    thresholds: list[int] | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of all true rotatable_bond_count_geq ground atoms."""
    rows = list(rotatable_bond_count_geq(df, mol_col=mol_col, id_col=id_col, thresholds=thresholds))
    return pd.DataFrame(rows, columns=["mol_id", "threshold"])


def build_has_rotatable_bond_df(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
) -> pd.DataFrame:
    """Return a DataFrame of all true has_rotatable_bond ground atoms."""
    rows = list(has_rotatable_bond(df, mol_col=mol_col, id_col=id_col))
    return pd.DataFrame(rows, columns=["mol_id"])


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
# Quick diagnostic: per-bond-type prevalence in dataset
# ---------------------------------------------------------------------------

def bond_type_prevalence(df: pd.DataFrame, mol_col: str = "mol") -> pd.Series:
    """
    Return fraction of molecules containing each bond type.
    Useful sanity check — aromatic and single should be near 1.0.
    """
    counts = {label: 0 for label in BOND_TYPE_MAP.values()}
    total = 0
    for mol in df[mol_col].dropna():
        total += 1
        for label in get_bond_types_present(mol):
            counts[label] += 1
    return pd.Series({k: v / total for k, v in counts.items()}).sort_values(ascending=False)


def rotatable_bond_distribution(df: pd.DataFrame, mol_col: str = "mol") -> pd.Series:
    """
    Return descriptive statistics for rotatable bond counts across the dataset.
    """
    counts = [
        get_rotatable_bond_count(mol)
        for mol in df[mol_col].dropna()
    ]
    return pd.Series(counts).describe()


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
    print("Bond type prevalence (fraction of molecules):")
    print(bond_type_prevalence(df).to_string())

    print("\nRotatable bond count distribution:")
    print(rotatable_bond_distribution(df).to_string())

    # --- has_bond_type ---
    hbt = build_has_bond_type_df(df)
    print(f"\nhas_bond_type: {len(hbt)} ground atoms")
    print(hbt.head(10).to_string(index=False))

    hbt_wide = (
        hbt.assign(present=True)
        .pivot_table(index="mol_id", columns="bond_type", values="present", fill_value=False)
    )
    print(f"\nhas_bond_type wide matrix shape: {hbt_wide.shape}")
    print(hbt_wide.head())

    # --- rotatable_bond_count_geq ---
    rbcg = build_rotatable_bond_count_geq_df(df)
    print(f"\nrotatable_bond_count_geq: {len(rbcg)} ground atoms")
    print(rbcg.head(10).to_string(index=False))

    rbcg["label"] = "rotbond_geq_" + rbcg["threshold"].astype(str)
    rbcg_wide = (
        rbcg[["mol_id", "label"]]
        .assign(present=True)
        .pivot_table(index="mol_id", columns="label", values="present", fill_value=False)
    )
    print(f"\nrotatable_bond_count_geq wide matrix shape: {rbcg_wide.shape}")
    print(rbcg_wide.head())

    # --- has_rotatable_bond ---
    hrb = build_has_rotatable_bond_df(df)
    print(f"\nhas_rotatable_bond: {len(hrb)} molecules ({len(hrb)/len(df):.1%} of dataset)")

    # Save all to CSV
    hbt.to_csv("has_bond_type.csv", index=False)
    rbcg[["mol_id", "threshold"]].to_csv("rotatable_bond_count_geq.csv", index=False)
    hrb.to_csv("has_rotatable_bond.csv", index=False)
    print("\nSaved has_bond_type.csv, rotatable_bond_count_geq.csv, has_rotatable_bond.csv")
