:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, nr_ar_lbd(+mol)).

:- modeb(1, smiles(+mol, #smiles)).

:- modeb(*, atom(+mol, -atom, #element, #charge, #bool)).

:- modeb(1, bond(+mol, -atom, -atom, #bond_type)).
:- modeb(1, bond(+mol, +atom, -atom, #bond_type)).
:- modeb(1, bond(+mol, -atom, +atom, #bond_type)).

:- modeb(*, ring(+mol, -ring, #ring_size)).

:- modeb(*, fg(+mol, -fg, #fg_type)).

:- modeb(1, num_atoms(+mol, #count)).
:- modeb(1, num_aromatic_atoms(+mol, #count)).
:- modeb(1, has_fg_amine(+mol)).
:- modeb(1, num_single_bonds(+mol, #count)).
:- modeb(1, has_six_membered_ring(+mol)).
:- modeb(1, num_rings_total(+mol, #count)).
:- modeb(1, num_carbon_atoms(+mol, #count)).
:- modeb(1, has_charged_atom(+mol)).

:- determination(nr_ar_lbd/1, smiles/2).
:- determination(nr_ar_lbd/1, atom/5).
:- determination(nr_ar_lbd/1, bond/4).
:- determination(nr_ar_lbd/1, ring/3).
:- determination(nr_ar_lbd/1, fg/3).
:- determination(nr_ar_lbd/1, num_atoms/2).
:- determination(nr_ar_lbd/1, num_aromatic_atoms/2).
:- determination(nr_ar_lbd/1, has_fg_amine/1).
:- determination(nr_ar_lbd/1, num_single_bonds/2).
:- determination(nr_ar_lbd/1, has_six_membered_ring/1).
:- determination(nr_ar_lbd/1, num_rings_total/2).
:- determination(nr_ar_lbd/1, num_carbon_atoms/2).
:- determination(nr_ar_lbd/1, has_charged_atom/1).