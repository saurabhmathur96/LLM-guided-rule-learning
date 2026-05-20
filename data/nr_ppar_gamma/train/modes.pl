% Aleph modes for Tox21. Types: + input, - output, # constant.

:- modeh(1, nr_ppar_gamma(+mol)).

:- modeb(*, smiles(+mol, #smiles)).

:- modeb(*, atom(+mol, -atom, #element, #charge, #bool)).

:- modeb(*, bond(+mol, -atom, -atom, #bond_type)).
:- modeb(*, bond(+mol, +atom, -atom, #bond_type)).
:- modeb(*, bond(+mol, -atom, +atom, #bond_type)).

:- modeb(*, ring(+mol, -ring, #ring_size)).

:- modeb(*, ring_bond(+mol, +ring, -atom, -atom)).
:- modeb(*, ring_bond(+mol, +ring, +atom, -atom)).
:- modeb(*, ring_bond(+mol, +ring, -atom, +atom)).
:- modeb(*, ring_bond(+mol, -ring, -atom, -atom)).
:- modeb(*, ring_bond(+mol, -ring, +atom, -atom)).

:- modeb(*, fg(+mol, -fg, #fg_type)).

:- determination(nr_ppar_gamma/1, smiles/2).
:- determination(nr_ppar_gamma/1, atom/5).
:- determination(nr_ppar_gamma/1, bond/4).
:- determination(nr_ppar_gamma/1, ring/3).
:- determination(nr_ppar_gamma/1, ring_bond/4).
:- determination(nr_ppar_gamma/1, fg/3).