has_n_atoms(Mol, N) :- findall(AtomKey, atom(Mol, AtomKey, _, _, _), AtomKeys), length(AtomKeys, N).
has_aromatic_atom(Mol) :- atom(Mol, _, _, _, true).
has_specific_element(Mol, Element) :- atom(Mol, _, Element, _, _).
has_n_rings(Mol, N) :- findall(RingKey, ring(Mol, RingKey, _), RingKeys), length(RingKeys, N).
has_ring_size(Mol, Size) :- ring(Mol, _, Size).
has_n_functional_group_occurrences(Mol, N) :- findall(FgOccurrence, fg(Mol, FgOccurrence, _), FgOccurrences), length(FgOccurrences, N).
has_functional_group_type(Mol, FgType) :- fg(Mol, _, FgType).