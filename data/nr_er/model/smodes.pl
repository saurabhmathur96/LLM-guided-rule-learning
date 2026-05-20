:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, nr_er(+mol)).

:- modeb(1, smiles(+mol, #smiles)).

:- modeb(*, atom(+mol, -atom, #element, #charge, #bool)).

:- modeb(*, bond(+mol, -atom, -atom, #bond_type)).
:- modeb(*, bond(+mol, +atom, -atom, #bond_type)).
:- modeb(*, bond(+mol, -atom, +atom, #bond_type)).

:- modeb(*, ring(+mol, -ring, #ring_size)).

:- modeb(*, fg(+mol, -fg, #fg_type)).

:- modeb(1, has_n_atoms(+mol, #n)).
:- modeb(1, has_aromatic_atom(+mol)).
:- modeb(1, has_specific_element(+mol, #element)).
:- modeb(1, has_n_rings(+mol, #n)).
:- modeb(1, has_ring_size(+mol, #size)).
:- modeb(1, has_n_functional_group_occurrences(+mol, #n)).
:- modeb(1, has_functional_group_type(+mol, #fg_type)).

:- determination(nr_er/1, smiles/2).
:- determination(nr_er/1, atom/5).
:- determination(nr_er/1, bond/4).
:- determination(nr_er/1, ring/3).
:- determination(nr_er/1, fg/3).
:- determination(nr_er/1, has_n_atoms/2).
:- determination(nr_er/1, has_aromatic_atom/1).
:- determination(nr_er/1, has_specific_element/2).
:- determination(nr_er/1, has_n_rings/2).
:- determination(nr_er/1, has_ring_size/2).
:- determination(nr_er/1, has_n_functional_group_occurrences/2).
:- determination(nr_er/1, has_functional_group_type/2).