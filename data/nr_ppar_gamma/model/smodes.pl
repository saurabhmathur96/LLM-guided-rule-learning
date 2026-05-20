:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, nr_ppar_gamma(+mol)).

:- modeb(1, smiles(+mol, #smiles)).

:- modeb(*, atom(+mol, -, #element, #charge, #bool)).

:- modeb(*, ring(+mol, -, #ring_size)).

:- modeb(*, fg(+mol, -, #fg_type)).

:- modeb(1, num_aromatic_atoms(+mol, #count)).
:- modeb(1, has_any_ring(+mol)).
:- modeb(1, num_nitrogen_atoms(+mol, #count)).
:- modeb(1, num_unique_ring_sizes(+mol, #count)).
:- modeb(1, num_distinct_fg_types(+mol, #count)).

:- determination(nr_ppar_gamma/1, smiles/2).
:- determination(nr_ppar_gamma/1, atom/5).
:- determination(nr_ppar_gamma/1, ring/3).
:- determination(nr_ppar_gamma/1, fg/3).
:- determination(nr_ppar_gamma/1, num_aromatic_atoms/2).
:- determination(nr_ppar_gamma/1, has_any_ring/1).
:- determination(nr_ppar_gamma/1, num_nitrogen_atoms/2).
:- determination(nr_ppar_gamma/1, num_unique_ring_sizes/2).
:- determination(nr_ppar_gamma/1, num_distinct_fg_types/2).