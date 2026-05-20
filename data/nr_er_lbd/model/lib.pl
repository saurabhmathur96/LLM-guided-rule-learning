num_c_atoms(Mol, Count) :- aggregate_all(count, atom(Mol, _, c, _, _), Count).
has_aromatic_atom(Mol) :- atom(Mol, _, _, _, true).
num_six_membered_rings(Mol, Count) :- aggregate_all(count, ring(Mol, _, 6), Count).
has_fluorine(Mol) :- atom(Mol, _, f, _, _).
num_ketone_fgs(Mol, Count) :- aggregate_all(count, fg(Mol, _, ketone), Count).