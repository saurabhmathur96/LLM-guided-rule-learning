num_atoms(Mol, Count) :- aggregate_all(count, atom(Mol, _, _, _, _), Count).
has_aromatic_atom(Mol) :- atom(Mol, _, _, _, true).
num_carbon_atoms(Mol, CountC) :- aggregate_all(count, (atom(Mol, _, c, _, _)), CountC).
num_rings(Mol, Count) :- aggregate_all(count, ring(Mol, _, _), Count).
has_six_membered_ring(Mol) :- ring(Mol, _, 6).
num_functional_groups(Mol, Count) :- aggregate_all(count, fg(Mol, _, _), Count).
has_hydroxyl_group(Mol) :- fg(Mol, _, 'hydroxyl').