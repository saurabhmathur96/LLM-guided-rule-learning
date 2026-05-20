num_atoms(Mol, Count) :- aggregate_all(count, atom(Mol, _, _, _, _), Count).
has_aromatic_atom(Mol) :- atom(Mol, _, _, _, true).
has_charged_atom(Mol) :- atom(Mol, _, _, FormalCharge, _), FormalCharge =\= 0.
num_rings(Mol, Count) :- aggregate_all(count, ring(Mol, _, _), Count).
has_six_membered_ring(Mol) :- ring(Mol, _, 6).
has_hydroxyl_fg(Mol) :- fg(Mol, _, hydroxyl).
num_double_bonds(Mol, Count) :- aggregate_all(count, bond(Mol, _, _, double), Count).
num_carbon_atoms(Mol, Count) :- aggregate_all(count, atom(Mol, _, c, _, _), Count).