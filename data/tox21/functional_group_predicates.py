"""
Functional group predicates for Tox21 rule learning background knowledge.
Covers four electrophilic / estrogenic toxicophore classes:

  has_michael_acceptor(mol_id)   -- alpha,beta-unsaturated carbonyl or analogues
  has_epoxide(mol_id)            -- three-membered cyclic ether
  has_quinone(mol_id)            -- ortho- or para-quinone / extended quinones
  has_phenol(mol_id)             -- aromatic ring bearing a hydroxyl group

Each class is detected by a prioritised list of SMARTS patterns. A molecule
matches the predicate if ANY pattern in its class matches. Patterns are ordered
from most specific to most general so that the match_details() helper can
report which subtype was found.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from rdkit import Chem
from rdkit.Chem import PandasTools
import pandas as pd


# ---------------------------------------------------------------------------
# SMARTS pattern registry
# ---------------------------------------------------------------------------

@dataclass
class FunctionalGroupPattern:
    """A named SMARTS pattern with a compiled RDKit query mol."""
    name: str          # human-readable subtype label
    smarts: str        # SMARTS string
    rationale: str     # one-line toxicological rationale
    mol: Chem.Mol = field(init=False, repr=False)

    def __post_init__(self):
        self.mol = Chem.MolFromSmarts(self.smarts)
        if self.mol is None:
            raise ValueError(f"Invalid SMARTS for '{self.name}': {self.smarts}")


@dataclass
class FunctionalGroupClass:
    """A named collection of SMARTS patterns defining one predicate."""
    predicate: str                        # e.g. "has_michael_acceptor"
    patterns: list[FunctionalGroupPattern]

    def matches(self, mol: Chem.Mol) -> bool:
        """True if any pattern in this class matches the molecule."""
        return any(mol.HasSubstructMatch(p.mol) for p in self.patterns)

    def matching_subtypes(self, mol: Chem.Mol) -> list[str]:
        """Return names of all matching patterns (for diagnostics)."""
        return [p.name for p in self.patterns if mol.HasSubstructMatch(p.mol)]


# ---------------------------------------------------------------------------
# Pattern definitions
# ---------------------------------------------------------------------------

MICHAEL_ACCEPTORS = FunctionalGroupClass(
    predicate="has_michael_acceptor",
    patterns=[
        # -- Carbonyl-based (classic alpha,beta-unsaturation) --
        FunctionalGroupPattern(
            name="enone",
            smarts="[CX3](=O)[CX3]=[CX3]",
            rationale="Alpha,beta-unsaturated ketone; canonical Michael acceptor "
                      "electrophile, reacts with Cys/Lys residues (SR-ARE).",
        ),
        FunctionalGroupPattern(
            name="enal",
            smarts="[CX3H1](=O)[CX3]=[CX3]",
            rationale="Alpha,beta-unsaturated aldehyde; more reactive than enones, "
                      "linked to protein adduct formation.",
        ),
        FunctionalGroupPattern(
            name="alpha_beta_unsaturated_ester",
            smarts="[CX3]=[CX3][CX3](=O)[OX2][#6]", # "[#6][CX3](=O)[OX2][#6]~[CX3]=[CX3]",
            rationale="Acrylate / methacrylate scaffold; common in industrial "
                      "chemicals, skin sensitiser (SR-ARE).",
        ),
        FunctionalGroupPattern(
            name="alpha_beta_unsaturated_amide",
            smarts="[NX3][CX3](=O)[CX3]=[CX3]",
            rationale="Acrylamide scaffold; electrophilic, acrylamide itself is "
                      "genotoxic (SR-p53, SR-ATAD5).",
        ),
        FunctionalGroupPattern(
            name="alpha_beta_unsaturated_acid",
            smarts="[OX2H1][CX3](=O)[CX3]=[CX3]",
            rationale="Acrylic acid; less reactive due to deprotonation at "
                      "physiological pH but still electrophilic.",
        ),
        FunctionalGroupPattern(
            name="alpha_beta_unsaturated_nitrile",
            smarts="[CX3]=[CX3][CX2]#N", #"[CX2]#N~[CX3]=[CX3]",
            rationale="Acrylonitrile-type; nitrile acts as EWG activating the "
                      "beta carbon toward nucleophilic addition.",
        ),
        FunctionalGroupPattern(
            name="alpha_beta_unsaturated_sulfone",
            smarts="[SX4](=O)(=O)[#6]~[CX3]=[CX3]",
            rationale="Vinyl sulfone; highly reactive electrophile used in "
                      "covalent probes, strong GSH depletors (SR-ARE).",
        ),
        FunctionalGroupPattern(
            name="alpha_beta_unsaturated_phosphonate",
            smarts="[PX4](=O)([OX2])[OX2]~[CX3]=[CX3]",
            rationale="Vinylphosphonate; less common but electrophilic EWG-activated "
                      "olefin.",
        ),
        # -- Heteroatom-activated olefins --
        FunctionalGroupPattern(
            name="vinyl_halide_activated",
            smarts="[F,Cl,Br,I][CX3]=[CX3][CX3](=O)",
            rationale="Halogenated Michael acceptor; halide acts as leaving group "
                      "enabling addition-elimination (SR-ARE).",
        ),
        FunctionalGroupPattern(
            name="maleimide",
            smarts="O=C1[CX3]=[CX3]C(=O)N1",
            rationale="Maleimide ring; highly efficient Cys-selective Michael "
                      "acceptor, common bioconjugation handle.",
        ),
        FunctionalGroupPattern(
            name="butenolide_michael",
            smarts="O=C1OC=C1",
            rationale="Gamma-butyrolactone with exocyclic/endocyclic unsaturation; "
                      "electrophilic carbonyl-adjacent olefin.",
        ),
        # -- Extended conjugation --
        FunctionalGroupPattern(
            name="arylidene_carbonyl",
            smarts="[cX3][CX3]=[CX3][CX3](=O)",
            rationale="Benzylidene carbonyl (chalcone-type); extended conjugation "
                      "activates beta-carbon, common NRF2 activator (SR-ARE).",
        ),
        FunctionalGroupPattern(
            name="methylene_quinone",
            smarts="O=C1C=CC(=C)C=C1",
            rationale="Para-quinone methide precursor; generates reactive methide "
                      "in situ, alkylates DNA (SR-p53, SR-ATAD5).",
        ),
    ],
)


EPOXIDES = FunctionalGroupClass(
    predicate="has_epoxide",
    patterns=[
        FunctionalGroupPattern(
            name="epoxide",
            smarts="[OX2r3]1[CX4r3][CX4r3]1",
            rationale="Simple aliphatic epoxide (oxirane); strained ring opens "
                      "under physiological conditions to form covalent DNA/protein "
                      "adducts (SR-p53, SR-ATAD5, SR-MMP).",
        ),
        FunctionalGroupPattern(
            name="arene_oxide",
            smarts="[OX2r3]1[cX3r3][cX3r3]1",
            rationale="Arene oxide; formed metabolically from aromatic rings "
                      "(CYP450), highly reactive toward DNA — classic PAH "
                      "genotoxicity mechanism.",
        ),
        FunctionalGroupPattern(
            name="vinyl_epoxide",
            smarts="[OX2r3]1[CX4r3][CX3r3]1=[CX3]",
            rationale="Vinyl epoxide; doubly activated — epoxide ring strain plus "
                      "allylic rearrangement pathway, extremely reactive electrophile.",
        ),
        FunctionalGroupPattern(
            name="epoxy_ketone",
            smarts="[CX3](=O)[CX4r3]1[OX2r3][CX4r3]1", # "[OX2r3]1[CX4r3][CX3r3]1[CX3](=O)",
            rationale="Alpha,beta-epoxy ketone; both the epoxide and the adjacent "
                      "carbonyl contribute electrophilicity (SR-ARE, SR-p53).",
        ),
    ],
)


QUINONES = FunctionalGroupClass(
    predicate="has_quinone",
    patterns=[
        FunctionalGroupPattern(
            name="para_quinone",
            smarts="O=C1C=CC(=O)C=C1",
            rationale="1,4-benzoquinone core; undergoes one-electron reduction to "
                      "semiquinone radical, redox cycling generates ROS and depletes "
                      "GSH (SR-ARE, SR-MMP, SR-p53).",
        ),
        FunctionalGroupPattern(
            name="ortho_quinone",
            smarts="O=C1C=CC=CC1=O",
            rationale="1,2-benzoquinone core; similar redox cycling to para-quinone, "
                      "also acts as direct Michael acceptor at C3/C4.",
        ),
        FunctionalGroupPattern(
            name="naphthoquinone",
            smarts="O=C1C=CC(=O)c2ccccc12",
            rationale="1,4-naphthoquinone; extended aromatic system increases "
                      "redox cycling efficiency and membrane penetration.",
        ),
        FunctionalGroupPattern(
            name="anthraquinone",
            smarts="O=C1c2ccccc2C(=O)c2ccccc21",
            rationale="9,10-anthraquinone; polycyclic quinone scaffold common in "
                      "natural dyes and antibiotics, DNA intercalator + redox cycler.",
        ),
        FunctionalGroupPattern(
            name="extended_para_quinone",
            smarts="O=C1[CX3]=[CX3][CX3](=O)[CX3]=[CX3]1",
            rationale="Generalised para-quinone allowing non-aromatic or "
                      "heteroatom-containing ring variants (e.g. plastoquinone "
                      "analogues, thymoquinone).",
        ),
        FunctionalGroupPattern(
            name="quinone_methide_precursor",
            smarts="[OX2H1]c1ccc(C=O)cc1",
            rationale="Para-hydroxybenzaldehyde scaffold; tautomerises to quinone "
                      "methide under basic/enzymatic conditions, alkylates nucleophiles.",
        ),
    ],
)


PHENOLS = FunctionalGroupClass(
    predicate="has_phenol",
    patterns=[
        FunctionalGroupPattern(
            name="phenol",
            smarts="[OX2H1]c1ccccc1",
            rationale="Monosubstituted phenol; mimics tyrosine, binds ER alpha/beta "
                      "and AR (NR-ER, NR-ER-LBD, NR-AR); also NRF2 activator "
                      "precursor (SR-ARE).",
        ),
        FunctionalGroupPattern(
            name="catechol",
            smarts="[OX2H1]c1ccccc1[OX2H1]",
            rationale="Ortho-diphenol; oxidised to ortho-quinone by CYP450/peroxidases, "
                      "strong redox cycler and protein arylator (SR-MMP, SR-ARE).",
        ),
        FunctionalGroupPattern(
            name="hydroquinone",
            smarts="[OX2H1]c1ccc([OX2H1])cc1",
            rationale="Para-diphenol; direct para-quinone precursor on oxidation; "
                      "bone marrow toxicity (benzene metabolite).",
        ),
        FunctionalGroupPattern(
            name="resorcinol",
            smarts="[OX2H1]c1cccc([OX2H1])c1",
            rationale="Meta-diphenol; weaker estrogenic activity than catechol/"
                      "hydroquinone but relevant for NR-ER binding.",
        ),
        FunctionalGroupPattern(
            name="bisphenol_scaffold",
            smarts="[OX2H1]c1ccc([CX4]([#6])[#6])cc1",
            rationale="Bisphenol A-type scaffold (phenol tethered through "
                      "quaternary carbon); well-characterised ER agonist (NR-ER, "
                      "NR-ER-LBD).",
        ),
        FunctionalGroupPattern(
            name="halogenated_phenol",
            smarts="[OX2H1]c1cc([F,Cl,Br,I])ccc1",
            rationale="Halogenated phenol; halogen substituents increase lipophilicity "
                      "and binding to nuclear receptors, common in industrial pollutants.",
        ),
        FunctionalGroupPattern(
            name="nitrophenol",
            smarts="[OX2H1]c1ccc([NX3+](=O)[OX1-])cc1",
            rationale="Para-nitrophenol; electron-withdrawing nitro group reduces "
                      "pKa and increases estrogenic binding affinity.",
        ),
        FunctionalGroupPattern(
            name="phenol_ether_precursor",
            smarts="[OX2H1]c1ccc([OX2][#6])cc1",
            rationale="Hydroxyanisole scaffold; O-demethylation by CYP2D6/2C9 "
                      "liberates catechol in vivo — relevant for metabolic activation.",
        ),
    ],
)


# Master registry: ordered for iteration in downstream code
FUNCTIONAL_GROUP_CLASSES: list[FunctionalGroupClass] = [
    MICHAEL_ACCEPTORS,
    EPOXIDES,
    QUINONES,
    PHENOLS,
]


# ---------------------------------------------------------------------------
# Predicate generators
# ---------------------------------------------------------------------------

def _unary_predicate(
    fg_class: FunctionalGroupClass,
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
) -> Iterator[tuple]:
    """Yield (mol_id,) for every molecule matching any pattern in fg_class."""
    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        if fg_class.matches(mol):
            yield (row[id_col],)


def has_michael_acceptor(df, mol_col="mol", id_col="mol_id"):
    yield from _unary_predicate(MICHAEL_ACCEPTORS, df, mol_col, id_col)

def has_epoxide(df, mol_col="mol", id_col="mol_id"):
    yield from _unary_predicate(EPOXIDES, df, mol_col, id_col)

def has_quinone(df, mol_col="mol", id_col="mol_id"):
    yield from _unary_predicate(QUINONES, df, mol_col, id_col)

def has_phenol(df, mol_col="mol", id_col="mol_id"):
    yield from _unary_predicate(PHENOLS, df, mol_col, id_col)


# ---------------------------------------------------------------------------
# DataFrame builders
# ---------------------------------------------------------------------------

def build_has_michael_acceptor_df(df, mol_col="mol", id_col="mol_id"):
    return pd.DataFrame(list(has_michael_acceptor(df, mol_col, id_col)), columns=["mol_id"])

def build_has_epoxide_df(df, mol_col="mol", id_col="mol_id"):
    return pd.DataFrame(list(has_epoxide(df, mol_col, id_col)), columns=["mol_id"])

def build_has_quinone_df(df, mol_col="mol", id_col="mol_id"):
    return pd.DataFrame(list(has_quinone(df, mol_col, id_col)), columns=["mol_id"])

def build_has_phenol_df(df, mol_col="mol", id_col="mol_id"):
    return pd.DataFrame(list(has_phenol(df, mol_col, id_col)), columns=["mol_id"])


# ---------------------------------------------------------------------------
# Subtype-level detail (useful for rule learning and debugging)
# ---------------------------------------------------------------------------

def build_subtype_detail_df(
    df: pd.DataFrame,
    mol_col: str = "mol",
    id_col: str = "mol_id",
) -> pd.DataFrame:
    """
    For each molecule, record every matching subtype across all four classes.
    Returns a long DataFrame with columns: mol_id, predicate, subtype.

    Useful for debugging SMARTS coverage and for extending rule learning
    with subtype-level predicates (e.g. has_michael_acceptor_subtype(mol, enone)).
    """
    records = []
    for _, row in df.iterrows():
        mol = row[mol_col]
        if mol is None:
            continue
        mol_id = row[id_col]
        for fg_class in FUNCTIONAL_GROUP_CLASSES:
            for subtype in fg_class.matching_subtypes(mol):
                records.append({
                    "mol_id":    mol_id,
                    "predicate": fg_class.predicate,
                    "subtype":   subtype,
                })
    return pd.DataFrame(records)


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

def predicate_prevalence(df: pd.DataFrame, mol_col: str = "mol") -> pd.Series:
    """Fraction of molecules satisfying each class-level predicate."""
    mols = df[mol_col].dropna().tolist()
    total = len(mols)
    counts = {fg.predicate: sum(fg.matches(m) for m in mols)
              for fg in FUNCTIONAL_GROUP_CLASSES}
    return pd.Series({k: v / total for k, v in counts.items()})


def subtype_prevalence(df: pd.DataFrame, mol_col: str = "mol") -> pd.Series:
    """Fraction of molecules matching each individual SMARTS pattern."""
    mols = df[mol_col].dropna().tolist()
    total = len(mols)
    counts = {}
    for fg_class in FUNCTIONAL_GROUP_CLASSES:
        for p in fg_class.patterns:
            key = f"{fg_class.predicate} / {p.name}"
            counts[key] = sum(1 for m in mols if m.HasSubstructMatch(p.mol))
    return pd.Series({k: v / total for k, v in counts.items()})


def validate_smarts() -> None:
    """Smoke-test all SMARTS patterns against known positive examples."""
    test_cases: list[tuple[str, str, str]] = [
        # (predicate, subtype, SMILES of a known positive)
        ("has_michael_acceptor", "enone",                      "CC(=O)C=C"),
        ("has_michael_acceptor", "enal",                       "O=CC=C"),
        ("has_michael_acceptor", "alpha_beta_unsaturated_ester","C=CC(=O)OCC"),
        ("has_michael_acceptor", "alpha_beta_unsaturated_amide","C=CC(=O)N"),
        ("has_michael_acceptor", "alpha_beta_unsaturated_nitrile","C=CC#N"),
        ("has_michael_acceptor", "maleimide",                  "O=C1C=CC(=O)N1"),
        ("has_michael_acceptor", "arylidene_carbonyl",         "O=CC=Cc1ccccc1"),
        ("has_epoxide",          "epoxide",                    "C1OC1"),
        ("has_epoxide",          "vinyl_epoxide",              "C=C1CO1"),
        ("has_epoxide",          "epoxy_ketone",               "O=CC1CO1"),
        ("has_quinone",          "para_quinone",               "O=C1C=CC(=O)C=C1"),
        ("has_quinone",          "ortho_quinone",              "O=C1C=CC=CC1=O"),
        ("has_quinone",          "naphthoquinone",             "O=C1C=CC(=O)c2ccccc12"),
        ("has_phenol",           "phenol",                     "Oc1ccccc1"),
        ("has_phenol",           "catechol",                   "Oc1ccccc1O"),
        ("has_phenol",           "hydroquinone",               "Oc1ccc(O)cc1"),
        ("has_phenol",           "nitrophenol",                "Oc1ccc([N+](=O)[O-])cc1"),
    ]

    pattern_index: dict[tuple[str, str], FunctionalGroupPattern] = {}
    for fg_class in FUNCTIONAL_GROUP_CLASSES:
        for p in fg_class.patterns:
            pattern_index[(fg_class.predicate, p.name)] = p

    passed = failed = 0
    for pred, subtype, smiles in test_cases:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"INVALID SMILES  {pred}/{subtype}: {smiles}")
            failed += 1
            continue
        key = (pred, subtype)
        if key not in pattern_index:
            print(f"UNKNOWN PATTERN {pred}/{subtype}")
            failed += 1
            continue
        p = pattern_index[key]
        if mol.HasSubstructMatch(p.mol):
            passed += 1
        else:
            print(f"FAIL  {pred}/{subtype}  SMILES={smiles}  SMARTS={p.smarts}")
            failed += 1

    print(f"\nSMART validation: {passed} passed, {failed} failed "
          f"out of {len(test_cases)} cases.")


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Validate all SMARTS patterns before touching any data
    print("=== SMARTS validation ===")
    validate_smarts()

    path = sys.argv[1] if len(sys.argv) > 1 else "tox21.csv"
    print(f"\nLoading {path} ...")
    df = load_tox21(path)
    print(f"  {len(df)} molecules loaded.")

    print("\n=== Class-level predicate prevalence ===")
    print(predicate_prevalence(df).to_string())

    print("\n=== Subtype-level prevalence ===")
    print(subtype_prevalence(df).to_string())

    # Build all predicate DataFrames
    dfs = {
        "has_michael_acceptor": build_has_michael_acceptor_df(df),
        "has_epoxide":          build_has_epoxide_df(df),
        "has_quinone":          build_has_quinone_df(df),
        "has_phenol":           build_has_phenol_df(df),
    }
    for name, pred_df in dfs.items():
        print(f"\n{name}: {len(pred_df)} ground atoms  "
              f"({len(pred_df)/len(df):.1%} of dataset)")
        pred_df.to_csv(f"{name}.csv", index=False)

    # Subtype detail for inspection / extended predicates
    detail = build_subtype_detail_df(df)
    detail.to_csv("functional_group_subtypes.csv", index=False)
    print(f"\nSubtype detail: {len(detail)} rows → functional_group_subtypes.csv")

    # Combined wide feature matrix
    all_frames = []
    for name, pred_df in dfs.items():
        all_frames.append(pred_df.assign(feature=name, present=True))
    wide = (
        pd.concat(all_frames, ignore_index=True)
        .pivot_table(index="mol_id", columns="feature", values="present", fill_value=False)
    )
    wide.to_csv("functional_group_wide.csv")
    print(f"Wide feature matrix: {wide.shape} → functional_group_wide.csv")
