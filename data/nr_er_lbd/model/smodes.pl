:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, nr_er_lbd(+mol)).

:- modeb(1, smiles(+mol, #smiles)).
:- modeb(*, atom(+mol, -atom, #element, #charge, #bool)).
:- modeb(*, ring(+mol, -ring, #ring_size)).
:- modeb(*, fg(+mol, -fg, #fg_type)).

% Aggregation predicates
:- modeb(1, num_c_atoms(+mol, #count)).
:- modeb(1, has_aromatic_atom(+mol)).
:- modeb(1, num_six_membered_rings(+mol, #count)).
:- modeb(1, has_fluorine(+mol)).
:- modeb(1, num_ketone_fgs(+mol, #count)).

:- determination(nr_er_lbd/1, smiles/2).
:- determination(nr_er_lbd/1, atom/5).
:- determination(nr_er_lbd/1, ring/3).
:- determination(nr_er_lbd/1, fg/3).
:- determination(nr_er_lbd/1, num_c_atoms/2).
:- determination(nr_er_lbd/1, has_aromatic_atom/1).
:- determination(nr_er_lbd/1, num_six_membered_rings/2).
:- determination(nr_er_lbd/1, has_fluorine/1).
:- determination(nr_er_lbd/1, num_ketone_fgs/2).