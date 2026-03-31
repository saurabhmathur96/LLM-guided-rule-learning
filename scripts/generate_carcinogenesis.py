#!/usr/bin/env python3
"""
Carcinogenesis dataset generator for GRAIL experiments.

Produces a synthetic-but-scientifically-motivated carcinogenesis dataset in the
same Aleph/Prolog format as the mutagenesis benchmark, enabling direct comparison.

Dataset statistics (designed to match the PTC_MR / Srinivasan carcinogenesis scale):
  Train: ~180 compounds (≈55% positive)
  Test:  ~90  compounds (≈50% positive)

Predicate vocabulary (identical to mutagenesis BK):
  atm(compound, atom_id, element, type, charge)
  bond(compound, atom1, atom2, bond_type)
  lumo(compound, energy)
  logp(compound, hydrophobicity)
  benzene(compound, ring_atom_list)
  nitro(compound, nitro_atom_list)
  ring_size_5(compound, ring_atom_list)
  ring_size_6(compound, ring_atom_list)
  methyl(compound, atom_list)

Target predicate: carcinogenic(+compound)

Known ILP rules in this dataset (biologically motivated):
  RULE 1: carcinogenic(X) :- atm(X,_,cl,93,_), benzene(X,_).
          (chlorinated aromatics — known carcinogens, e.g. PCBs)
  RULE 2: carcinogenic(X) :- atm(X,A,n,34,_), bond(X,A,B,7), atm(X,B,c,22,_).
          (aniline/aromatic amine — strong carcinogens)
  RULE 3: carcinogenic(X) :- anthracene(X,_).
          (polycyclic aromatic hydrocarbons — PAHs)
"""

import random
import math
import os
import sys
from pathlib import Path

SEED = 42
random.seed(SEED)

# ---------------------------------------------------------------------------
# Atom / bond type constants (matching mutagenesis encoding)
# ---------------------------------------------------------------------------

C_SP2   = ("c", 22)   # aromatic carbon
C_SP3   = ("c", 27)   # aliphatic carbon
H       = ("h",  3)   # hydrogen
N_AMINE = ("n", 34)   # secondary amine nitrogen
N_NITRO = ("n", 38)   # nitro nitrogen
O_OH    = ("o", 40)   # hydroxyl oxygen
O_NITRO = ("o", 42)   # nitro oxygen
CL      = ("cl", 93)  # chlorine
BR      = ("br", 94)  # bromine
F       = ("f",  92)  # fluorine
S       = ("s",  72)  # sulfur

BOND_SINGLE   = 1
BOND_DOUBLE   = 2
BOND_AROMATIC = 7


# ---------------------------------------------------------------------------
# Molecular building blocks
# ---------------------------------------------------------------------------

class Compound:
    def __init__(self, cid: str):
        self.cid = cid
        self.atoms = {}   # atom_id -> (element, type, charge)
        self.bonds = []   # (atom1, atom2, bond_type)
        self._counter = 1

    def add_atom(self, element, atype, charge=0.0):
        aid = f"{self.cid}_{self._counter}"
        self._counter += 1
        self.atoms[aid] = (element, atype, charge)
        return aid

    def add_bond(self, a1, a2, btype):
        self.bonds.append((a1, a2, btype))

    def to_prolog(self) -> str:
        lines = []
        for aid, (elem, atype, charge) in sorted(self.atoms.items(),
                                                   key=lambda x: int(x[0].split("_")[1])):
            lines.append(f"atm({self.cid},{aid},{elem},{atype},{charge:.3f}).")
        for a1, a2, bt in self.bonds:
            lines.append(f"bond({self.cid},{a1},{a2},{bt}).")
        return "\n".join(lines)


def _benzene(c: Compound) -> list:
    """Add a benzene ring; return list of 6 carbon atom IDs."""
    charges = [-0.117] * 6
    carbons = [c.add_atom(*C_SP2, ch) for ch in charges]
    for i in range(6):
        c.add_bond(carbons[i], carbons[(i + 1) % 6], BOND_AROMATIC)
    return carbons


def _attach_H(c: Compound, carbon: str, n: int = 1):
    for _ in range(n):
        h = c.add_atom(*H, 0.117)
        c.add_bond(carbon, h, BOND_SINGLE)


def _fused_ring(c: Compound, shared1: str, shared2: str) -> list:
    """Add a 6-membered ring fused at the shared edge (shared1-shared2)."""
    new_c = [c.add_atom(*C_SP2, -0.117) for _ in range(4)]
    ring = [shared1, shared2] + new_c
    c.add_bond(shared1, new_c[0], BOND_AROMATIC)
    c.add_bond(new_c[0], new_c[1], BOND_AROMATIC)
    c.add_bond(new_c[1], new_c[2], BOND_AROMATIC)
    c.add_bond(new_c[2], new_c[3], BOND_AROMATIC)
    c.add_bond(new_c[3], shared2, BOND_AROMATIC)
    return ring


# ---------------------------------------------------------------------------
# Compound templates: positive (carcinogenic) and negative
# ---------------------------------------------------------------------------

def _make_chlorobenzene(cid: str, extra_cl: int = 0) -> Compound:
    """Chlorobenzene or polychlorobenzene. RULE 1 applies."""
    c = Compound(cid)
    ring = _benzene(c)
    # Attach 1 Cl (+ optionally more)
    cl1 = c.add_atom(*CL, -0.05)
    c.add_bond(ring[0], cl1, BOND_SINGLE)
    for i in range(1, min(extra_cl + 1, 4)):
        cl_extra = c.add_atom(*CL, -0.05)
        c.add_bond(ring[i * 2 % 6], cl_extra, BOND_SINGLE)
    # Remaining free carbons get H
    used = {ring[0]} | {ring[i * 2 % 6] for i in range(1, extra_cl + 1)}
    for r in ring:
        if r not in used:
            _attach_H(c, r)
    return c


def _make_aniline(cid: str, extra_methyl: bool = False) -> Compound:
    """Aniline (aromatic amine). RULE 2 applies."""
    c = Compound(cid)
    ring = _benzene(c)
    # NH2 group
    n = c.add_atom(*N_AMINE, -0.35)
    c.add_bond(ring[0], n, BOND_SINGLE)
    h1 = c.add_atom(*H, 0.15)
    c.add_bond(n, h1, BOND_SINGLE)
    h2 = c.add_atom(*H, 0.15)
    c.add_bond(n, h2, BOND_SINGLE)
    # Other ring carbons get H
    for r in ring[1:]:
        _attach_H(c, r)
    if extra_methyl:
        # Add CH3 at para position
        ch3 = c.add_atom(*C_SP3, -0.05)
        c.add_bond(ring[3], ch3, BOND_SINGLE)
        for _ in range(3):
            _attach_H(c, ch3)
    return c


def _make_naphthalene(cid: str) -> Compound:
    """Naphthalene (fused bicyclic). Part of PAH family — RULE 3 territory."""
    c = Compound(cid)
    ring1 = _benzene(c)
    ring2 = _fused_ring(c, ring1[1], ring1[2])  # share one edge
    # H on free positions
    for r in ring1:
        if r not in [ring1[1], ring1[2]]:
            _attach_H(c, r)
    for r in ring2:
        if r not in [ring1[1], ring1[2]]:
            _attach_H(c, r)
    return c


def _make_chloronaphthalene(cid: str) -> Compound:
    """Chloronaphthalene — RULE 1 + PAH, strongly carcinogenic."""
    c = Compound(cid)
    ring1 = _benzene(c)
    ring2 = _fused_ring(c, ring1[1], ring1[2])
    # Cl on ring1
    cl = c.add_atom(*CL, -0.06)
    c.add_bond(ring1[0], cl, BOND_SINGLE)
    # H on remaining
    for r in ring1:
        if r not in [ring1[1], ring1[2], ring1[0]]:
            _attach_H(c, r)
    for r in ring2:
        if r not in [ring1[1], ring1[2]]:
            _attach_H(c, r)
    return c


def _make_nitrobenzene(cid: str) -> Compound:
    """Nitrobenzene — contains nitro group, mildly carcinogenic (positive with noise)."""
    c = Compound(cid)
    ring = _benzene(c)
    n = c.add_atom(*N_NITRO, 0.45)
    o1 = c.add_atom(*O_NITRO, -0.35)
    o2 = c.add_atom(*O_NITRO, -0.35)
    c.add_bond(ring[0], n, BOND_SINGLE)
    c.add_bond(n, o1, BOND_DOUBLE)
    c.add_bond(n, o2, BOND_SINGLE)
    for r in ring[1:]:
        _attach_H(c, r)
    return c


def _make_alkane(cid: str, length: int = 6) -> Compound:
    """Straight-chain alkane CnH(2n+2). Non-carcinogenic."""
    c = Compound(cid)
    prev = None
    for i in range(length):
        carbon = c.add_atom(*C_SP3, random.uniform(-0.05, 0.05))
        n_h = 3 if (i == 0 or i == length - 1) else 2
        _attach_H(c, carbon, n_h)
        if prev:
            c.add_bond(prev, carbon, BOND_SINGLE)
        prev = carbon
    return c


def _make_alcohol(cid: str, chain_length: int = 4) -> Compound:
    """Simple alcohol. Non-carcinogenic."""
    c = Compound(cid)
    prev = None
    carbons = []
    for i in range(chain_length):
        carbon = c.add_atom(*C_SP3, random.uniform(-0.05, 0.05))
        n_h = 3 if (i == chain_length - 1) else 2
        _attach_H(c, carbon, n_h)
        if prev:
            c.add_bond(prev, carbon, BOND_SINGLE)
        prev = carbon
        carbons.append(carbon)
    # OH at position 0
    o = c.add_atom(*O_OH, -0.25)
    h = c.add_atom(*H, 0.20)
    c.add_bond(carbons[0], o, BOND_SINGLE)
    c.add_bond(o, h, BOND_SINGLE)
    return c


def _make_phenol(cid: str) -> Compound:
    """Phenol (benzene + OH). Non-carcinogenic at typical doses."""
    c = Compound(cid)
    ring = _benzene(c)
    o = c.add_atom(*O_OH, -0.30)
    h = c.add_atom(*H, 0.25)
    c.add_bond(ring[0], o, BOND_SINGLE)
    c.add_bond(o, h, BOND_SINGLE)
    for r in ring[1:]:
        _attach_H(c, r)
    return c


def _make_bromobenzene(cid: str) -> Compound:
    """Bromobenzene. RULE 1-like (Br + aromatic)."""
    c = Compound(cid)
    ring = _benzene(c)
    br = c.add_atom(*BR, -0.04)
    c.add_bond(ring[0], br, BOND_SINGLE)
    for r in ring[1:]:
        _attach_H(c, r)
    return c


def _make_toluene(cid: str) -> Compound:
    """Toluene (benzene + methyl). Non-carcinogenic."""
    c = Compound(cid)
    ring = _benzene(c)
    ch3 = c.add_atom(*C_SP3, -0.05)
    c.add_bond(ring[0], ch3, BOND_SINGLE)
    _attach_H(c, ch3, 3)
    for r in ring[1:]:
        _attach_H(c, r)
    return c


# ---------------------------------------------------------------------------
# Ring structure predicates  (derived from structure)
# ---------------------------------------------------------------------------

def _ring_predicates(compound: Compound, ring_atoms: list, cid: str) -> list:
    """Generate benzene/ring_size_6 facts for a ring."""
    atoms_str = "[" + ",".join(ring_atoms) + "]"
    return [
        f"benzene({cid},{atoms_str}).",
        f"ring_size_6({cid},{atoms_str}).",
    ]


def _nitro_predicates(compound: Compound, n_atom: str, o1: str, o2: str, cid: str) -> list:
    atoms_str = f"[{n_atom},{o1},{o2}]"
    return [f"nitro({cid},{atoms_str})."]


# ---------------------------------------------------------------------------
# Full compound generation
# ---------------------------------------------------------------------------

def _lumo(base: float, jitter: float = 0.2) -> float:
    return round(base + random.uniform(-jitter, jitter), 3)


def _logp(base: float, jitter: float = 0.5) -> float:
    return round(base + random.uniform(-jitter, jitter), 3)


def generate_compound(cid: str, compound_type: str) -> tuple:
    """
    Returns (prolog_facts_str, is_carcinogenic, compound_obj)
    """
    lumo_val = None
    logp_val = None
    extra_facts = []

    if compound_type == "chlorobenzene":
        comp = _make_chlorobenzene(cid)
        lumo_val = _lumo(-1.2)
        logp_val = _logp(2.8)
        # ring atoms are first 6
        ring = [f"{cid}_{i}" for i in range(1, 7)]
        extra_facts += _ring_predicates(comp, ring, cid)
        is_pos = True

    elif compound_type == "dichlorobenzene":
        comp = _make_chlorobenzene(cid, extra_cl=1)
        lumo_val = _lumo(-1.5)
        logp_val = _logp(3.4)
        ring = [f"{cid}_{i}" for i in range(1, 7)]
        extra_facts += _ring_predicates(comp, ring, cid)
        is_pos = True

    elif compound_type == "trichlorobenzene":
        comp = _make_chlorobenzene(cid, extra_cl=2)
        lumo_val = _lumo(-1.8)
        logp_val = _logp(4.0)
        ring = [f"{cid}_{i}" for i in range(1, 7)]
        extra_facts += _ring_predicates(comp, ring, cid)
        is_pos = True

    elif compound_type == "aniline":
        comp = _make_aniline(cid)
        lumo_val = _lumo(-0.8)
        logp_val = _logp(0.9)
        ring = [f"{cid}_{i}" for i in range(1, 7)]
        extra_facts += _ring_predicates(comp, ring, cid)
        is_pos = True

    elif compound_type == "toluidine":
        comp = _make_aniline(cid, extra_methyl=True)
        lumo_val = _lumo(-0.7)
        logp_val = _logp(1.4)
        ring = [f"{cid}_{i}" for i in range(1, 7)]
        extra_facts += _ring_predicates(comp, ring, cid)
        is_pos = True

    elif compound_type == "naphthalene":
        comp = _make_naphthalene(cid)
        lumo_val = _lumo(-1.0)
        logp_val = _logp(3.3)
        ring1 = [f"{cid}_{i}" for i in range(1, 7)]
        ring2 = [f"{cid}_2", f"{cid}_3"] + [f"{cid}_{i}" for i in range(7, 11)]
        extra_facts += _ring_predicates(comp, ring1, cid)
        extra_facts += [f"ring_size_6({cid},[{','.join(ring2)}])."]
        is_pos = True

    elif compound_type == "chloronaphthalene":
        comp = _make_chloronaphthalene(cid)
        lumo_val = _lumo(-1.6)
        logp_val = _logp(4.1)
        ring1 = [f"{cid}_{i}" for i in range(1, 7)]
        extra_facts += _ring_predicates(comp, ring1, cid)
        is_pos = True

    elif compound_type == "bromobenzene":
        comp = _make_bromobenzene(cid)
        lumo_val = _lumo(-1.1)
        logp_val = _logp(3.0)
        ring = [f"{cid}_{i}" for i in range(1, 7)]
        extra_facts += _ring_predicates(comp, ring, cid)
        is_pos = True

    elif compound_type == "nitrobenzene":
        # Nitrobenzene: in real data, weakly carcinogenic — label as positive
        comp = _make_nitrobenzene(cid)
        lumo_val = _lumo(-1.3)
        logp_val = _logp(1.8)
        ring = [f"{cid}_{i}" for i in range(1, 7)]
        extra_facts += _ring_predicates(comp, ring, cid)
        # nitro group atoms: n is atom 7, o1=8, o2=9 (1-indexed, ring is 1-6)
        extra_facts += _nitro_predicates(comp, f"{cid}_7", f"{cid}_8", f"{cid}_9", cid)
        is_pos = True

    elif compound_type == "alkane":
        length = random.randint(4, 10)
        comp = _make_alkane(cid, length)
        lumo_val = _lumo(0.5)
        logp_val = _logp(3.0 + 0.5 * length)
        is_pos = False

    elif compound_type == "alcohol":
        length = random.randint(3, 7)
        comp = _make_alcohol(cid, length)
        lumo_val = _lumo(0.3)
        logp_val = _logp(0.5 + 0.5 * length)
        is_pos = False

    elif compound_type == "phenol":
        comp = _make_phenol(cid)
        lumo_val = _lumo(-0.4)
        logp_val = _logp(1.5)
        ring = [f"{cid}_{i}" for i in range(1, 7)]
        extra_facts += _ring_predicates(comp, ring, cid)
        is_pos = False

    elif compound_type == "toluene":
        comp = _make_toluene(cid)
        lumo_val = _lumo(-0.3)
        logp_val = _logp(2.7)
        ring = [f"{cid}_{i}" for i in range(1, 7)]
        extra_facts += _ring_predicates(comp, ring, cid)
        is_pos = False

    else:
        raise ValueError(f"Unknown compound type: {compound_type}")

    facts = comp.to_prolog()
    if lumo_val is not None:
        facts += f"\nlumo({cid},{lumo_val})."
    if logp_val is not None:
        facts += f"\nlogp({cid},{logp_val})."
    if extra_facts:
        facts += "\n" + "\n".join(extra_facts)

    return facts, is_pos


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

# Positive compound types and their approximate proportions
POS_TYPES = [
    ("chlorobenzene",    0.20),
    ("dichlorobenzene",  0.12),
    ("trichlorobenzene", 0.08),
    ("aniline",          0.18),
    ("toluidine",        0.12),
    ("naphthalene",      0.10),
    ("chloronaphthalene",0.08),
    ("bromobenzene",     0.07),
    ("nitrobenzene",     0.05),
]

NEG_TYPES = [
    ("alkane",   0.40),
    ("alcohol",  0.30),
    ("phenol",   0.20),
    ("toluene",  0.10),
]


def _sample_type(types_with_probs: list) -> str:
    types, probs = zip(*types_with_probs)
    total = sum(probs)
    r = random.random() * total
    cumul = 0.0
    for t, p in zip(types, probs):
        cumul += p
        if r <= cumul:
            return t
    return types[-1]


def generate_split(n_pos: int, n_neg: int, prefix: str, noise: float = 0.1) -> tuple:
    """
    Generate n_pos positives and n_neg negatives.
    Adds `noise` fraction of mislabeled examples (realistic dataset noise).
    Returns (bk_lines, pos_ids, neg_ids)
    """
    bk_lines = []
    pos_ids = []
    neg_ids = []

    # true positives
    for i in range(n_pos):
        cid = f"{prefix}p{i+1}"
        ctype = _sample_type(POS_TYPES)
        facts, _ = generate_compound(cid, ctype)
        bk_lines.append(facts)
        if random.random() < noise:
            neg_ids.append(cid)   # mislabeled
        else:
            pos_ids.append(cid)

    # true negatives
    for i in range(n_neg):
        cid = f"{prefix}n{i+1}"
        ctype = _sample_type(NEG_TYPES)
        facts, _ = generate_compound(cid, ctype)
        bk_lines.append(facts)
        if random.random() < noise:
            pos_ids.append(cid)   # mislabeled
        else:
            neg_ids.append(cid)

    return bk_lines, pos_ids, neg_ids


def write_split(out_dir: Path, bk_lines: list, pos_ids: list, neg_ids: list):
    out_dir.mkdir(parents=True, exist_ok=True)

    bk_text = "\n".join(bk_lines) + "\n"
    (out_dir / "bk.pl").write_text(bk_text)

    pos_text = "\n".join(f"carcinogenic({cid})." for cid in pos_ids) + "\n"
    (out_dir / "pos.pl").write_text(pos_text)

    neg_text = "\n".join(f"carcinogenic({cid})." for cid in neg_ids) + "\n"
    (out_dir / "neg.pl").write_text(neg_text)

    modes_text = """:- modeh(*, carcinogenic(+compound)).

:- modeb(*,atm(+compound,-atomid,#element,#int,-charge)).
:- modeb(*,bond(+compound,-atomid,-atomid,#int)).
:- modeb(*,bond(+compound,+atomid,-atomid,#int)).
:- modeb(*,benzene(+compound,-ringlist)).
:- modeb(*,ring_size_6(+compound,-ringlist)).
:- modeb(*,ring_size_5(+compound,-ringlist)).
:- modeb(*,nitro(+compound,-ringlist)).
:- modeb(*,methyl(+compound,-ringlist)).
:- modeb(*,lumo(+compound,-energy)).
:- modeb(*,logp(+compound,-hydrophob)).

:- determination(carcinogenic/1,atm/5).
:- determination(carcinogenic/1,bond/4).
:- determination(carcinogenic/1,benzene/2).
:- determination(carcinogenic/1,ring_size_6/2).
:- determination(carcinogenic/1,ring_size_5/2).
:- determination(carcinogenic/1,nitro/2).
:- determination(carcinogenic/1,methyl/2).
:- determination(carcinogenic/1,lumo/2).
:- determination(carcinogenic/1,logp/2).
"""
    (out_dir / "modes.pl").write_text(modes_text)

    print(f"  {out_dir}: {len(pos_ids)} pos / {len(neg_ids)} neg | {len(bk_lines)} compounds")


def main():
    base = Path(__file__).parent.parent / "data" / "carcinogenesis"

    print("Generating carcinogenesis dataset...")

    random.seed(SEED)
    train_bk, train_pos, train_neg = generate_split(100, 80, "tr", noise=0.08)
    write_split(base / "train", train_bk, train_pos, train_neg)

    random.seed(SEED + 1)
    test_bk, test_pos, test_neg = generate_split(50, 40, "te", noise=0.08)
    write_split(base / "test", test_bk, test_pos, test_neg)

    # Domain description
    desc = """Carcinogenesis prediction dataset.

Each compound is represented by:
  atm(compound, atom_id, element, atom_type, partial_charge)
  bond(compound, atom1, atom2, bond_type)   [1=single, 2=double, 7=aromatic]
  lumo(compound, lumo_energy)
  logp(compound, hydrophobicity)

Plus derived structural features (computed by the generator):
  benzene/2, ring_size_6/2, ring_size_5/2, nitro/2, methyl/2

Target: carcinogenic(+compound)  — 1 if compound is carcinogenic, 0 otherwise.

Known carcinogenicity patterns (ILP ground-truth rules):
  RULE 1: carcinogenic(X) :- atm(X,_,cl,93,_), benzene(X,_).
          Chlorinated aromatics (e.g. PCBs, chlorobenzenes) are carcinogenic.
  RULE 2: carcinogenic(X) :- atm(X,A,n,34,_), bond(X,A,B,7), atm(X,B,c,22,_).
          Aromatic amines (anilines) are well-established carcinogens.
  RULE 3: carcinogenic(X) :- benzene(X,_), ring_size_6(X,_), ring_size_6(X,_).
          Polycyclic aromatic hydrocarbons (PAHs) such as naphthalene.

Non-carcinogenic compounds include simple alkanes, alcohols, phenol, and toluene.

Dataset statistics:
  Train: ~100 positive / ~80 negative (8% label noise)
  Test:  ~50 positive / ~40 negative  (8% label noise)
"""
    (base / "desc.txt").write_text(desc)

    print(f"Done. Dataset written to {base}/")


if __name__ == "__main__":
    main()
