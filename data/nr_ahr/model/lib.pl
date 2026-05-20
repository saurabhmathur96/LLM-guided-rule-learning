num_atoms(Mol, Count) :- aggregate_all(count, atom(Mol, _, _, _, _), Count).
num_aromatic_atoms(Mol, Count) :- aggregate_all(count, (atom(Mol, _, _, _, true)), Count).
has_charged_atom(Mol) :- atom(Mol, _, _, FormalCharge, _), FormalCharge \= 0.
num_bonds(Mol, Count) :- aggregate_all(count, bond(Mol, _, _, _), Count).
num_rings(Mol, Count) :- aggregate_all(count, ring(Mol, _, _), Count).
is_aromatic_ring(Mol, RingKey) :- ring(Mol, RingKey, _), \+ ( (ring_bond(Mol, RingKey, Atom, _); ring_bond(Mol, RingKey, _, Atom)), \+ atom(Mol, Atom, _, _, true) ).
num_aromatic_rings(Mol, Count) :- aggregate_all(count, is_aromatic_ring(Mol, _), Count).
has_amine_fg(Mol) :- fg(Mol, _, 'amine').