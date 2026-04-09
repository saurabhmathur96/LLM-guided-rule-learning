num_distinct_atom_types(Mol, N) :- findall(Type, has_atom(Mol, Type), Types), list_to_set(Types, UniqueTypes), length(UniqueTypes, N).
num_distinct_bond_types(Mol, N) :- findall(Type, has_bond_type(Mol, Type), Types), list_to_set(Types, UniqueTypes), length(UniqueTypes, N).
total_ring_count(Mol, N) :- aggregate_all(max(K), ring_count_geq(Mol, K), N).
largest_ring_size(Mol, MaxSize) :- aggregate_all(max(Size), has_ring_size(Mol, Size), MaxSize).
num_distinct_heteroatoms_in_rings(Mol, N) :- findall(Heteroatom, has_heterocycle(Mol, Heteroatom), Heteroatoms), list_to_set(Heteroatoms, UniqueHeteroatoms), length(UniqueHeteroatoms, N).
has_rotatable_bond_and_fused_rings(Mol) :- has_rotatable_bond(Mol), has_fused_rings(Mol).
num_specific_functional_groups(Mol, N) :- findall(FG, ( (has_michael_acceptor(Mol), FG = michael_acceptor) ; (has_epoxide(Mol), FG = epoxide) ; (has_quinone(Mol), FG = quinone) ; (has_phenol(Mol), FG = phenol) ), FGs), list_to_set(FGs, UniqueFGs), length(UniqueFGs, N).
rotatable_bond_count(Mol, N) :- aggregate_all(max(K), rotatable_bond_count_geq(Mol, K), N).
has_high_rotatable_bond_to_ring_ratio(Mol) :- rotatable_bond_count(Mol, R), total_ring_count(Mol, N), N > 0, R > N * 2.