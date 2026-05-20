num_atoms(Mol, Count) :- aggregate_all(count, atom(Mol, _, _, _, _), Count).
num_aromatic_atoms(Mol, Count) :- aggregate_all(count, (atom(Mol, _, _, _, true)), Count).
has_fg_amine(Mol) :- fg(Mol, _, amine).
num_single_bonds(Mol, Count) :- aggregate_all(count, bond(Mol, _, _, single), Count).
has_six_membered_ring(Mol) :- ring(Mol, _, 6).
num_rings_total(Mol, Count) :- aggregate_all(count, ring(Mol, _, _), Count).
num_carbon_atoms(Mol, Count) :- aggregate_all(count, atom(Mol, _, c, _, _), Count).
has_charged_atom(Mol) :- atom(Mol, _, _, Charge, _), Charge \= 0.