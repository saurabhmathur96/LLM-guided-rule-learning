"""
Tox21 → Aleph ILP file generator
----------------------------------
Outputs:
  <out_dir>/
    bk.pl                         -- background knowledge
    <label>/<split>/pos.pl
    <label>/<split>/neg.pl

Schema
------
  atom(Mol, AtomKey, Element, FormalCharge).
  bond(Mol, Atom1, Atom2, BondType).
  ring(Mol, RingKey, Size).
  ring_bond(Mol, RingKey, Atom1, Atom2).
  fg(Mol, FgOccurrence, FunctionalGroup).


Derived predicates (simplified by fixes 1 and 4)
  atom_in_ring(Mol, K)   :- ring_bond(Mol, _, K, _) ; ring_bond(Mol, _, _, K).
  is_aromatic_atom(Mol,K):- atom(Mol, K, _, _, aromatic).   % from atom/5 post-fix4
  is_aromatic(Mol)       :- is_aromatic_atom(Mol, _).
  has_heterocycle(Mol,E) :- ring_bond(Mol,_,K,_), atom(Mol,K,E,_,_), E\\=c.
  has_fused_rings(Mol)   :- ring_bond(Mol,R1,A1,A2), ring_bond(Mol,R2,A1,A2), R1\\=R2.
  degree(Mol,K,D)        :- findall(_,(bond(Mol,K,_,_);bond(Mol,_,K,_)),Bs), length(Bs,D).
  rotatable_bond(Mol,A1,A2) :- bond(Mol,A1,A2,single),
                                \\+ring_bond(Mol,_,A1,A2),
                                degree(Mol,A1,D1), D1>1,
                                degree(Mol,A2,D2), D2>1.
"""

import re, json
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Fragments


# ---------------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------------

def prolog_atom(s: str) -> str:
    s = s.lower().replace("-", "_").replace(" ", "_")
    if not re.match(r"^[a-z_][a-z0-9_]*$", s):
        s = f"'{s}'"
    return s

def mol_atom(mol_id: str) -> str:
    return prolog_atom(mol_id)

def assay_functor(col: str) -> str:
    return prolog_atom(col)


# ---------------------------------------------------------------------------
# Functional group registry
# ---------------------------------------------------------------------------

FUNCTIONAL_GROUPS = {
    # Oxygen-containing
    "fr_Al_OH":            "aliphatic_oh",
    "fr_Ar_OH":            "aromatic_oh",
    "fr_phenol":           "phenol",
    "fr_ether":            "ether",
    "fr_methoxy":          "methoxy",
    "fr_aldehyde":         "aldehyde",
    "fr_ketone":           "ketone",
    "fr_C_O":              "carbonyl",
    "fr_ester":            "ester",
    "fr_epoxide":          "epoxide",
    "fr_lactone":          "lactone",
    "fr_COO":              "carboxylic_acid",
    "fr_Ar_COO":           "aromatic_carboxylic_acid",
    "fr_Al_COO":           "aliphatic_carboxylic_acid",
    # Nitrogen-containing
    "fr_NH2":              "primary_amine",
    "fr_NH1":              "secondary_amine",
    "fr_NH0":              "tertiary_amine",
    "fr_Ar_NH":            "aromatic_nh",
    "fr_Ar_N":             "aromatic_n",
    "fr_ArN":              "aromatic_n_ring",
    "fr_aniline":          "aniline",
    "fr_amide":            "amide",
    "fr_amidine":          "amidine",
    "fr_nitrile":          "nitrile",
    "fr_nitro":            "nitro",
    "fr_nitro_arom":       "aromatic_nitro",
    "fr_nitroso":          "nitroso",
    "fr_imine":            "imine",
    "fr_Imine":            "imine_ring",
    "fr_imide":            "imide",
    "fr_N_O":              "n_oxide",
    "fr_quatN":            "quaternary_n",
    "fr_guanido":          "guanidine",
    "fr_azide":            "azide",
    "fr_azo":              "azo",
    "fr_urea":             "urea",
    "fr_lactam":           "lactam",
    "fr_priamide":         "primary_amide",
    "fr_pyridine":         "pyridine",
    "fr_imidazole":        "imidazole",
    "fr_oxazole":          "oxazole",
    "fr_oxime":            "oxime",
    "fr_HOCCN":            "beta_aminoalcohol",
    # Sulfur-containing
    "fr_SH":               "thiol",
    "fr_C_S":              "thioether",
    "fr_sulfide":          "sulfide",
    "fr_sulfone":          "sulfone",
    "fr_sulfonamd":        "sulfonamide",
    "fr_thiazole":         "thiazole",
    "fr_thiophene":        "thiophene",
    "fr_thiocyan":         "thiocyanate",
    "fr_isothiocyan":      "isothiocyanate",
    # Phosphorus
    "fr_phos_acid":        "phosphoric_acid",
    "fr_phos_ester":       "phosphoric_ester",
    # Halogens
    "fr_halogen":          "halogen",
    "fr_alkyl_halide":     "alkyl_halide",
    # Aromatic / ring systems
    "fr_benzene":          "benzene",
    "fr_furan":            "furan",
    "fr_bicyclic":         "bicyclic",
    "fr_Nhpyrrole":        "nh_pyrrole",
    "fr_morpholine":       "morpholine",
    "fr_piperdine":        "piperidine",
    "fr_piperzine":        "piperazine",
    "fr_tetrazole":        "tetrazole",
    "fr_dihydropyridine":  "dihydropyridine",
    "fr_benzodiazepine":   "benzodiazepine",
    "fr_barbitur":         "barbiturate",
    # Miscellaneous
    "fr_isocyan":          "isocyanate",
    "fr_alkyl_carbamate":  "alkyl_carbamate",
    "fr_allylic_oxid":     "allylic_oxidation_site",
    "fr_aryl_methyl":      "aryl_methyl",
    "fr_unbrch_alkane":    "unbranched_alkane",
    "fr_term_acetylene":   "terminal_acetylene",
    "fr_diazo":            "diazo",
    "fr_hdrzine":          "hydrazine",
    "fr_hdrzone":          "hydrazone",
    "fr_para_hydroxylation": "para_hydroxylation_site",
    "fr_Ndealkylation1":   "n_dealkylation_site_1",
    "fr_Ndealkylation2":   "n_dealkylation_site_2",
}

_FG_CHECKERS = [
    (getattr(Fragments, fn), pl)
    for fn, pl in FUNCTIONAL_GROUPS.items()
    if getattr(Fragments, fn, None) is not None
]


# ---------------------------------------------------------------------------
# Background knowledge
# ---------------------------------------------------------------------------

# Fix 4: 'aromatic' bond type is removed after Kekulization.
BOND_TYPE_NAME = {1.0: "single", 2.0: "double", 3.0: "triple"}


def molecule_facts(mol_id: str, smiles: str, mol) -> list[str]:
    mid   = mol_atom(mol_id)
    lines = []

    # smiles/2 — original input SMILES, single-quoted so all SMILES special
    # characters (parentheses, =, [], @, /) are valid Prolog atoms.
    # Single quotes inside SMILES are escaped by doubling ('').
    escaped = smiles.replace("\\", "\\\\").replace("'", "''")
    lines.append(f"smiles({mid}, '{escaped}').")


    # Fix 4: Kekulize so every bond has an explicit single/double/triple type.
    # clearAromaticFlags=False keeps atom.GetIsAromatic() intact so we can
    # store it on the atom and derive is_aromatic_atom without needing bond type.
    Chem.Kekulize(mol, clearAromaticFlags=False)

    # atom/5  (fix 2: 'AtomKey' — opaque join key; fix 4: IsAromatic now on atom)
    for atom in mol.GetAtoms():
        lines.append(
            f"atom({mid}, {atom.GetIdx()}, {atom.GetSymbol().lower()}, "
            f"{atom.GetFormalCharge()}, {str(atom.GetIsAromatic()).lower()})."
        )

    # bond/4  (fix 1: Atom1 < Atom2 always)
    bond_set = set()
    for bond in mol.GetBonds():
        a1, a2 = sorted([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
        btype = BOND_TYPE_NAME.get(bond.GetBondTypeAsDouble(), "other")
        lines.append(f"bond({mid}, {a1}, {a2}, {btype}).")
        bond_set.add((a1, a2))

    # ring/3 and ring_bond/4  (fix 1: Atom1 < Atom2; fix 2: RingKey; fix 3: integrity check)
    ri = mol.GetRingInfo()
    bond_idx_to_atoms = {
        b.GetIdx(): tuple(sorted([b.GetBeginAtomIdx(), b.GetEndAtomIdx()]))
        for b in mol.GetBonds()
    }
    for ring_key, bond_idxs in enumerate(ri.BondRings()):
        size = len(bond_idxs)
        lines.append(f"ring({mid}, {ring_key}, {size}).")
        for bi in bond_idxs:
            a1, a2 = bond_idx_to_atoms[bi]   # already sorted (fix 1)
            # Fix 3: integrity check — every ring_bond must have a bond/4 counterpart
            assert (a1, a2) in bond_set, (
                f"ring_bond ({a1},{a2}) in {mol_id} ring {ring_key} "
                f"has no corresponding bond/4 fact"
            )
            lines.append(f"ring_bond({mid}, {ring_key}, {a1}, {a2}).")

    # fg/3  (fix 2: FgOccurrence — opaque blank node, not a chemical identifier)
    fg_occurrence = 0
    for fn, pl_name in _FG_CHECKERS:
        for _ in range(fn(mol)):
            lines.append(f"fg({mid}, {fg_occurrence}, {pl_name}).")
            fg_occurrence += 1

    return lines


def bk_facts(df: pd.DataFrame) -> list[str]:
    lines = []
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(row["smiles"])
        mid = mol_atom(row["mol_id"])
        if mol is None:
            lines.append(f"% WARNING: could not parse SMILES for {mid}")
            continue
        lines.append(f"% --- {row['mol_id']} ---")
        lines.extend(molecule_facts(row["mol_id"], row["smiles"], mol))
        lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Example files
# ---------------------------------------------------------------------------

def example_facts(mol_ids: list, functor: str) -> list[str]:
    return [f"{functor}({mol_atom(m)})." for m in mol_ids]


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------

def split_ids(pos_ids: list, neg_ids: list, test_size: float = 0.2, seed: int = 0):
    from sklearn.model_selection import train_test_split

    def safe_split(ids):
        if len(ids) < 2:
            return ids, []
        return train_test_split(ids, test_size=test_size, random_state=seed)

    pos_train, pos_test = safe_split(pos_ids)
    neg_train, neg_test = safe_split(neg_ids)
    return pos_train, pos_test, neg_train, neg_test


# ---------------------------------------------------------------------------
# Write helper
# ---------------------------------------------------------------------------

def write_pl(path: Path, header: str, lines: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(header.rstrip() + "\n\n")
        f.write("\n".join(lines) + "\n")



TARGET_FULL_NAMES = {
    "NR-AR":         "Nuclear Receptor: Androgen Receptor (full length)",
    "NR-AR-LBD":     "Nuclear Receptor: Androgen Receptor, Ligand-Binding Domain",
    "NR-AhR":        "Nuclear Receptor: Aryl Hydrocarbon Receptor",
    "NR-Aromatase":  "Nuclear Receptor: Aromatase",
    "NR-ER":         "Nuclear Receptor: Estrogen Receptor Alpha (full length)",
    "NR-ER-LBD":     "Nuclear Receptor: Estrogen Receptor Alpha, Ligand-Binding Domain",
    "NR-PPAR-gamma": "Nuclear Receptor: Peroxisome Proliferator-Activated Receptor Gamma",
    "SR-ARE":        "Stress Response: Antioxidant Response Element (Nrf2/ARE pathway)",
    "SR-ATAD5":      "Stress Response: ATPase Family AAA Domain-Containing Protein 5",
    "SR-HSE":        "Stress Response: Heat Shock Element",
    "SR-MMP":        "Stress Response: Mitochondrial Membrane Potential",
    "SR-p53":        "Stress Response: p53 Tumour Suppressor Pathway",
}



if __name__ == "__main__":
    csv_path   = Path("tox21.csv")
    out_dir    = Path("output")
    desc_src   = Path("desc.txt")
    modes_src  = Path("modes.pl")
 
    df = pd.read_csv(csv_path)
    assay_cols = [c for c in df.columns if c not in ("smiles", "mol_id")]
 
    desc_text  = desc_src.read_text()
    modes_body = modes_src.read_text()
 
    for col in assay_cols:
        functor = assay_functor(col)
        labeled = df[df[col].notna()].copy()
        pos_ids = labeled[labeled[col] == 1]["mol_id"].tolist()
        neg_ids = labeled[labeled[col] == 0]["mol_id"].tolist()
 
        pos_train, pos_test, neg_train, neg_test = split_ids(pos_ids, neg_ids)
 
        # config.json — written once at the target level
        target_dir = out_dir / functor
        target_dir.mkdir(parents=True, exist_ok=True)
        config = {"target": f"{functor}(A)", "sample_size": 10}
        (target_dir / "config.json").write_text(json.dumps(config, indent=4) + "\n")
 
        # Molecules in each split
        split_mol_ids = {
            "train": set(pos_train + neg_train),
            "test":  set(pos_test  + neg_test),
        }
 
        for split, (pos, neg) in [("train", (pos_train, neg_train)),
                                   ("test",  (pos_test,  neg_test))]:
            base = out_dir / functor / split
            base.mkdir(parents=True, exist_ok=True)
 
            # desc.txt
            full_name = TARGET_FULL_NAMES.get(col, col)
            target_header = f"Target: {col}\nFull name: {full_name}\n\n"
            (out_dir / functor / "desc.txt").write_text(target_header + desc_text)

 
            # bk.pl — only molecules in this split
            split_df  = df[df["mol_id"].isin(split_mol_ids[split])]
            bk_lines  = bk_facts(split_df)
            write_pl(base / "bk.pl",
                     "% Tox21 background knowledge. See desc.txt for schema.",
                     bk_lines)
 
            # pos.pl / neg.pl
            write_pl(base / "pos.pl",
                     f"% Positive examples — {col} | {split}",
                     example_facts(pos, functor))
            write_pl(base / "neg.pl",
                     f"% Negative examples — {col} | {split}",
                     example_facts(neg, functor))
 
            # modes.pl — only in train; modeh for this target prepended
            if split == "train":
                (base / "modes.pl").write_text(modes_body.format(target=functor))
 
            print(f"  {functor}/{split}  pos={len(pos)}  neg={len(neg)}")
 
    print(f"\nDone. Files under {out_dir}")
