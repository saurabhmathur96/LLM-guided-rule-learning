:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, sr_are(+mol)).

:- modeb(1, smiles(+mol, #smiles)).
:- modeb(1, atom(+mol, -atom, #element, #charge, #bool)).
:- modeb(1, ring(+mol, -ring, #ring_size)).
:- modeb(1, fg(+mol, -fg, #fg_type)).

:- modeb(1, num_atoms(+mol, #count)).
:- modeb(1, num_aromatic_atoms(+mol, #count)).
:- modeb(1, has_element(+mol, #element)).
:- modeb(1, num_rings(+mol, #count)).
:- modeb(1, has_ring_size(+mol, #size)).
:- modeb(1, num_functional_groups(+mol, #count)).
:- modeb(1, has_functional_group(+mol, #fg_type)).

:- determination(sr_are/1, smiles/2).
:- determination(sr_are/1, atom/5).
:- determination(sr_are/1, ring/3).
:- determination(sr_are/1, fg/3).
:- determination(sr_are/1, num_atoms/2).
:- determination(sr_are/1, num_aromatic_atoms/2).
:- determination(sr_are/1, has_element/2).
:- determination(sr_are/1, num_rings/2).
:- determination(sr_are/1, has_ring_size/2).
:- determination(sr_are/1, num_functional_groups/2).
:- determination(sr_are/1, has_functional_group/2).