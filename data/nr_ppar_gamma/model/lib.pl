num_aromatic_atoms(Mol, Count) :- findall(AtomKey, (atom(Mol, AtomKey, _, _, true)), AromaticAtomKeys), length(AromaticAtomKeys, Count).
has_any_ring(Mol) :- ring(Mol, _, _).
num_nitrogen_atoms(Mol, Count) :- findall(AtomKey, (atom(Mol, AtomKey, n, _, _)), NitrogenAtomKeys), length(NitrogenAtomKeys, Count).
num_unique_ring_sizes(Mol, Count) :- findall(Size, ring(Mol, _, Size), AllSizes), sort(AllSizes, UniqueSizes), length(UniqueSizes, Count).
num_distinct_fg_types(Mol, Count) :- findall(Type, fg(Mol, _, Type), AllTypes), sort(AllTypes, UniqueTypes), length(UniqueTypes, Count).