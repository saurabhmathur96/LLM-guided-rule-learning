:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, sr_atad5(+mol)).

:- modeb(1, smiles(+mol, #smiles)).
:- modeb(*, atom(+mol, -atom, #element, #charge, #bool)).
:- modeb(*, ring(+mol, -ring, #ring_size)).
:- modeb(*, fg(+mol, -fg, #fg_type)).

% Aggregation predicates
:- modeb(1, num_atoms(+mol, #count)).
:- modeb(1, has_aromatic_atom(+mol)).
:- modeb(1, num_carbon_atoms(+mol, #countc)).
:- modeb(1, num_rings(+mol, #count)).
:- modeb(1, has_six_membered_ring(+mol)).
:- modeb(1, num_functional_groups(+mol, #count)).
:- modeb(1, has_hydroxyl_group(+mol)).

:- determination(sr_atad5/1, smiles/2).
:- determination(sr_atad5/1, atom/5).
:- determination(sr_atad5/1, ring/3).
:- determination(sr_atad5/1, fg/3).
:- determination(sr_atad5/1, num_atoms/2).
:- determination(sr_atad5/1, has_aromatic_atom/1).
:- determination(sr_atad5/1, num_carbon_atoms/2).
:- determination(sr_atad5/1, num_rings/2).
:- determination(sr_atad5/1, has_six_membered_ring/1).
:- determination(sr_atad5/1, num_functional_groups/2).
:- determination(sr_atad5/1, has_hydroxyl_group/1).