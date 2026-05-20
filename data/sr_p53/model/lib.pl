num_atoms_of_element(Mol, Element, Count) :- findall(AtomKey, atom(Mol, AtomKey, Element, _, _), Atoms), length(Atoms, Count).
has_ring_of_size(Mol, Size) :- ring(Mol, _, Size).
num_functional_group_occurrences(Mol, FunctionalGroup, Count) :- findall(FgOcc, fg(Mol, FgOcc, FunctionalGroup), FgOccurrences), length(FgOccurrences, Count).
has_aromatic_atom(Mol) :- atom(Mol, _, _, _, true).
num_distinct_bond_types(Mol, Count) :- findall(BondType, bond(Mol, _, _, BondType), AllBondTypes), sort(AllBondTypes, DistinctBondTypes), length(DistinctBondTypes, Count).