"""
Atom-level predicates for Tox21 rule learning background knowledge.

Predicates computed:
  has_atom(mol_id, atom_type)          -- molecule contains >= 1 atom of given element
  atom_count_geq(mol_id, atom_type, k) -- molecule contains >= k atoms of given element
"""

from rdkit import Chem
from rdkit.Chem import PandasTools
import pandas as pd
from collections import Counter
from typing import Iterator


# ---------------------------------------------------------------------------
# Elements of interest for Tox21 toxicity endpoints
# ---------------------------------------------------------------------------

ELEMENTS_OF_INTEREST = [
    "C", "N", "O", "S", "P",          # organic backbone & heteroatoms
    "F", "Cl", "Br", "I",             # halogens (lipophilicity, metabolic stability)
    "Se", "As", "Hg", "Pb", "Cd",     # heavy metals / metalloids (genotoxicity)
]

# Thresholds for atom_count_geq — biologically motivated
COUNT_THRESHOLDS: dict[str, list[int]] = {
    "C":  [10, 20, 30],       # chain length / scaffold size
    "N":  [1, 2, 3],          # nitrogen-richness
    "O":  [1, 2, 4],          # oxygen-richness / hydroxyl density
    "S":  [1, 2],             # sulfur presence (sulfonyl, thiol)
    "F":  [1, 3],             # mono- vs. poly-fluorination
    "Cl": [1, 2],             # mono- vs. poly-chlorination
    "Br": [1, 2],
    "I":  [1],
    "P":  [1],
    "Se": [1],
    "As": [1],
    "Hg": [1],
    "Pb": [1],
    "Cd": [1],
}


# ---------------------------------------------------------------------------
# Core atom-counting utility
# ---------------------------------------------------------------------------

def get_atom_counts(mol: Chem.Mol) -> Counter:
    """Return element symbol → count for all heavy atoms in molecule."""
    return Counter(atom.GetSymbol() for atom in mol.GetAtoms())


# ---------------------------------------------------------------------------
# Predicate generators — yield (mol_id, ...) tuples
# ---------------------------------------------------------------------------

def has_atom(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    elements: list[str] | None = None,
) -> Iterator[tuple]:
    """
    Yield (mol_id, atom_type) for every molecule that contains at least one
    heavy atom of the given element symbol.

    Predicate schema:
        has_atom/2 :: (mol_id: str, atom_type: str) -> bool
    """
    if elements is None:
        elements = ELEMENTS_OF_INTEREST
    elements_set = set(elements)

    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        mol_id = row[id_col]
        counts = get_atom_counts(mol)
        for elem in elements_set:
            if counts.get(elem, 0) >= 1:
                yield (mol_id, elem)


def atom_count_geq(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    thresholds: dict[str, list[int]] | None = None,
) -> Iterator[tuple]:
    """
    Yield (mol_id, atom_type, k) for every (molecule, element, threshold k)
    where the molecule contains >= k atoms of that element.

    Predicate schema:
        atom_count_geq/3 :: (mol_id: str, atom_type: str, k: int) -> bool
    """
    if thresholds is None:
        thresholds = COUNT_THRESHOLDS

    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        mol_id = row[id_col]
        counts = get_atom_counts(mol)
        for elem, ks in thresholds.items():
            n = counts.get(elem, 0)
            for k in ks:
                if n >= k:
                    yield (mol_id, elem, k)


# ---------------------------------------------------------------------------
# DataFrame builders — one row per true ground atom
# ---------------------------------------------------------------------------

def build_has_atom_df(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    elements: list[str] | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of all true has_atom ground atoms."""
    rows = list(has_atom(df, mol_col=mol_col, id_col=id_col, elements=elements))
    return pd.DataFrame(rows, columns=["mol_id", "atom_type"])


def build_atom_count_geq_df(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
    thresholds: dict[str, list[int]] | None = None,
) -> pd.DataFrame:
    """Return a DataFrame of all true atom_count_geq ground atoms."""
    rows = list(atom_count_geq(df, mol_col=mol_col, id_col=id_col, thresholds=thresholds))
    return pd.DataFrame(rows, columns=["mol_id", "atom_type", "threshold"])


# ---------------------------------------------------------------------------
# Helper: load Tox21 CSV and add RDKit mol objects
# ---------------------------------------------------------------------------

def load_tox21(path: str) -> pd.DataFrame:
    """
    Load Tox21 CSV, parse SMILES into RDKit Mol objects.
    Rows with invalid SMILES are kept but mol column is None.
    """
    df = pd.read_csv(path)
    PandasTools.AddMoleculeColumnToFrame(df, smilesCol="smiles", molCol="mol", includeFingerprints=False)
    n_failed = df["mol"].isna().sum()
    if n_failed:
        print(f"Warning: {n_failed} SMILES failed to parse and will be skipped.")
    return df


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "tox21.csv"
    print(f"Loading {path} ...")
    df = load_tox21(path)
    print(f"  {len(df)} molecules loaded.")

    # --- has_atom ---
    ha = build_has_atom_df(df)
    print(f"\nhas_atom: {len(ha)} ground atoms")
    print(ha.head(10).to_string(index=False))

    # Pivot to wide format: molecule × element presence matrix
    ha_wide = (
        ha.assign(present=True)
        .pivot_table(index="mol_id", columns="atom_type", values="present", fill_value=False)
    )
    print(f"\nhas_atom wide matrix shape: {ha_wide.shape}")
    print(ha_wide.head())

    # --- atom_count_geq ---
    acg = build_atom_count_geq_df(df)
    print(f"\natom_count_geq: {len(acg)} ground atoms")
    print(acg.head(10).to_string(index=False))

    # Readable label for wide matrix columns: e.g. "N_geq_2"
    acg["label"] = acg["atom_type"] + "_geq_" + acg["threshold"].astype(str)
    acg_wide = (
        acg[["mol_id", "label"]]
        .assign(present=True)
        .pivot_table(index="mol_id", columns="label", values="present", fill_value=False)
    )
    print(f"\natom_count_geq wide matrix shape: {acg_wide.shape}")
    print(acg_wide.head())

    # Save both to CSV
    ha.to_csv("has_atom.csv", index=False)
    acg[["mol_id", "atom_type", "threshold"]].to_csv("atom_count_geq.csv", index=False)
    print("\nSaved has_atom.csv and atom_count_geq.csv")
