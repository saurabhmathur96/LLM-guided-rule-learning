:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, nr_ahr(+mol)).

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
:- modeb(*, fg(+mol, -fg, #fg_type)).

:- modeb(1, num_atoms(+mol, #count)).
:- modeb(1, num_aromatic_atoms(+mol, #count)).
:- modeb(1, has_charged_atom(+mol)).
:- modeb(1, num_bonds(+mol, #count)).
:- modeb(1, num_rings(+mol, #count)).
:- modeb(1, num_aromatic_rings(+mol, #count)).
:- modeb(1, has_amine_fg(+mol)).

:- determination(nr_ahr/1, smiles/2).
:- determination(nr_ahr/1, atom/5).
:- determination(nr_ahr/1, bond/4).
:- determination(nr_ahr/1, ring/3).
:- determination(nr_ahr/1, ring_bond/4).
:- determination(nr_ahr/1, fg/3).
:- determination(nr_ahr/1, num_atoms/2).
:- determination(nr_ahr/1, num_aromatic_atoms/2).
:- determination(nr_ahr/1, has_charged_atom/1).
:- determination(nr_ahr/1, num_bonds/2).
:- determination(nr_ahr/1, num_rings/2).
:- determination(nr_ahr/1, num_aromatic_rings/2).
:- determination(nr_ahr/1, has_amine_fg/1).