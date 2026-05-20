num_atoms(Mol, Count) :- findall(AtomKey, atom(Mol, AtomKey, _, _, _), AtomKeys), length(AtomKeys, Count).
num_aromatic_atoms(Mol, Count) :- findall(AtomKey, atom(Mol, AtomKey, _, _, true), AromaticAtomKeys), length(AromaticAtomKeys, Count).
has_element(Mol, Element) :- atom(Mol, _, Element, _, _).
num_rings(Mol, Count) :- findall(RingKey, ring(Mol, RingKey, _), RingKeys), length(RingKeys, Count).
has_ring_size(Mol, Size) :- ring(Mol, _, Size).
num_functional_groups(Mol, Count) :- findall(FgOccurrence, fg(Mol, FgOccurrence, _), FgOccurrences), length(FgOccurrences, Count).
has_functional_group(Mol, FgType) :- fg(Mol, _, FgType).