:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, nr_aromatase(+mol)).

:- modeb(1, smiles(+mol, #smiles)).

:- modeb(*, atom(+mol, -atom, #element, #charge, #bool)).

:- modeb(*, bond(+mol, -atom, -atom, #bond_type)).
:- modeb(*, bond(+mol, +atom, -atom, #bond_type)).
:- modeb(*, bond(+mol, -atom, +atom, #bond_type)).

:- modeb(*, ring(+mol, -ring, #ring_size)).

:- modeb(*, ring_bond(+mol, +ring, -atom, -atom)).
:- modeb(*, ring_bond(+mol, +ring, +atom, -atom)).
:- modeb(*, ring_bond(+mol, -ring, -atom, -atom)).
:- modeb(*, ring_bond(+mol, -ring, +atom, -atom)).
:- modeb(*, ring_bond(+mol, -ring, -atom, +atom)).

:- modeb(*, fg(+mol, -fg, #fg_type)).

:- modeb(1, num_aromatic_carbons(+mol, #count)).
:- modeb(1, has_amine_group(+mol)).
:- modeb(1, num_6_membered_rings(+mol, #count)).
:- modeb(1, has_double_bond(+mol)).

:- determination(nr_aromatase/1, smiles/2).
:- determination(nr_aromatase/1, atom/5).
:- determination(nr_aromatase/1, bond/4).
:- determination(nr_aromatase/1, ring/3).
:- determination(nr_aromatase/1, ring_bond/4).
:- determination(nr_aromatase/1, fg/3).
:- determination(nr_aromatase/1, num_aromatic_carbons/2).
:- determination(nr_aromatase/1, has_amine_group/1).
:- determination(nr_aromatase/1, num_6_membered_rings/2).
:- determination(nr_aromatase/1, has_double_bond/1).