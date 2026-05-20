:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, sr_p53(+mol)).

:- modeb(1, smiles(+mol, #smiles)).
:- modeb(*, atom(+mol, -atom, #element, #charge, #bool)).
:- modeb(1, bond(+mol, -atom, -atom, #bond_type)).
:- modeb(*, ring(+mol, -ring, #ring_size)).
:- modeb(*, fg(+mol, -fg, #fg_type)).

:- modeb(1, num_atoms_of_element(+mol, #element, #count)).
:- modeb(1, has_ring_of_size(+mol, #ring_size)).
:- modeb(1, num_functional_group_occurrences(+mol, #fg_type, #count)).
:- modeb(1, has_aromatic_atom(+mol)).
:- modeb(1, num_distinct_bond_types(+mol, #count)).

:- determination(sr_p53/1, smiles/2).
:- determination(sr_p53/1, atom/5).
:- determination(sr_p53/1, bond/4).
:- determination(sr_p53/1, ring/3).
:- determination(sr_p53/1, fg/3).
:- determination(sr_p53/1, num_atoms_of_element/3).
:- determination(sr_p53/1, has_ring_of_size/2).
:- determination(sr_p53/1, num_functional_group_occurrences/3).
:- determination(sr_p53/1, has_aromatic_atom/1).
:- determination(sr_p53/1, num_distinct_bond_types/2).