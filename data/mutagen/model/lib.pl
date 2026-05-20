num_atoms(Drug, Count) :- findall(AtomID, atm(Drug, AtomID, _, _, _), Atoms), length(Atoms, Count).
has_nitrogen(Drug) :- atm(Drug, _, n, _, _).
num_benzene_rings(Drug, Count) :- findall(Ring, benzene(Drug, Ring), Rings), length(Rings, Count).
has_nitro_group(Drug) :- nitro(Drug, _).
num_double_bonds(Drug, Count) :- findall(1, bond(Drug, _, _, 2), Ones), length(Ones, Count).
has_hetero_aromatic_5_ring(Drug) :- hetero_aromatic_5_ring(Drug, _).
num_methyl_groups(Drug, Count) :- findall(MethylGroup, methyl(Drug, MethylGroup), MethylGroups), length(MethylGroups, Count).