:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, nr_ar(+mol)).

:- modeb(1, smiles(+mol, #smiles)).
:- modeb(*, atom(+mol, -atom, #element, #charge, #bool)).
:- modeb(*, bond(+mol, -atom, -atom, #bond_type)).
:- modeb(*, ring(+mol, -ring, #ring_size)).
:- modeb(*, fg(+mol, -fg, #fg_type)).

:- modeb(1, num_atoms(+mol, #count)).
:- modeb(1, has_aromatic_atom(+mol)).
:- modeb(1, has_charged_atom(+mol)).
:- modeb(1, num_rings(+mol, #count)).
:- modeb(1, has_six_membered_ring(+mol)).
:- modeb(1, has_hydroxyl_fg(+mol)).
:- modeb(1, num_double_bonds(+mol, #count)).
:- modeb(1, num_carbon_atoms(+mol, #count)).

:- determination(nr_ar/1, smiles/2).
:- determination(nr_ar/1, atom/5).
:- determination(nr_ar/1, bond/4).
:- determination(nr_ar/1, ring/3).
:- determination(nr_ar/1, fg/3).
:- determination(nr_ar/1, num_atoms/2).
:- determination(nr_ar/1, has_aromatic_atom/1).
:- determination(nr_ar/1, has_charged_atom/1).
:- determination(nr_ar/1, num_rings/2).
:- determination(nr_ar/1, has_six_membered_ring/1).
:- determination(nr_ar/1, has_hydroxyl_fg/1).
:- determination(nr_ar/1, num_double_bonds/2).
:- determination(nr_ar/1, num_carbon_atoms/2).