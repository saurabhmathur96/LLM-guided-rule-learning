:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, sr_hse(+mol)).

:- modeb(1, smiles(+mol, #smiles)).
:- modeb(*, atom(+mol, -atom, #element, #charge, #bool)).
:- modeb(*, ring(+mol, -ring, #ring_size)).
:- modeb(*, fg(+mol, -fg, #fg_type)).

:- modeb(1, num_atoms(+mol, #count)).
:- modeb(1, num_element_atoms(+mol, #element, #count)).
:- modeb(1, has_aromatic_atom(+mol)).
:- modeb(1, num_rings_of_size(+mol, #size, #count)).
:- modeb(1, has_functional_group(+mol, #fg_type)).
:- modeb(1, num_bonds(+mol, #count)).
:- modeb(1, num_aromatic_bonds(+mol, #count)).
:- modeb(1, num_ring_bonds(+mol, #count)).

:- determination(sr_hse/1, smiles/2).
:- determination(sr_hse/1, atom/5).
:- determination(sr_hse/1, ring/3).
:- determination(sr_hse/1, fg/3).
:- determination(sr_hse/1, num_atoms/2).
:- determination(sr_hse/1, num_element_atoms/3).
:- determination(sr_hse/1, has_aromatic_atom/1).
:- determination(sr_hse/1, num_rings_of_size/3).
:- determination(sr_hse/1, has_functional_group/2).
:- determination(sr_hse/1, num_bonds/2).
:- determination(sr_hse/1, num_aromatic_bonds/2).
:- determination(sr_hse/1, num_ring_bonds/2).