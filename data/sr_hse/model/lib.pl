num_atoms(Mol, Count) :- findall(AK, atom(Mol, AK, _, _, _), AtomKeys), length(AtomKeys, Count).
num_element_atoms(Mol, Element, Count) :- findall(AK, atom(Mol, AK, Element, _, _), AtomKeys), length(AtomKeys, Count).
has_aromatic_atom(Mol) :- atom(Mol, _, _, _, true).
num_rings_of_size(Mol, Size, Count) :- findall(RK, ring(Mol, RK, Size), RingKeys), length(RingKeys, Count).
has_functional_group(Mol, FgType) :- fg(Mol, _, FgType).
num_bonds(Mol, Count) :- findall((A1,A2), bond(Mol, A1, A2, _), Bonds), length(Bonds, Count).
num_aromatic_bonds(Mol, Count) :- findall(bond(A1,A2), (bond(Mol, A1, A2, _), atom(Mol, A1, _, _, true), atom(Mol, A2, _, _, true)), AromaticBonds), length(AromaticBonds, Count).
num_ring_bonds(Mol, Count) :- findall((A1,A2), ring_bond(Mol, _, A1, A2), RingBonds), length(RingBonds, Count).