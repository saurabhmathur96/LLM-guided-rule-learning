num_aromatic_carbons(Mol, Count) :- aggregate_all(count, (atom(Mol, _, c, 0, true)), Count).
has_amine_group(Mol) :- fg(Mol, _, amine).
num_6_membered_rings(Mol, Count) :- aggregate_all(count, ring(Mol, _, 6), Count).
has_double_bond(Mol) :- bond(Mol, _, _, double).