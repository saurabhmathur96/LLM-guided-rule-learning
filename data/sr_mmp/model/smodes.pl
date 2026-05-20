:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, sr_mmp(+mol)).

:- modeb(1, smiles(+mol, #smiles)).
:- modeb(*, atom(+mol, -atom, #element, #charge, #bool)).
:- modeb(*, bond(+mol, -atom, -atom, #bond_type)).
:- modeb(*, ring(+mol, -ring, #ring_size)).
:- modeb(*, fg(+mol, -fg, #fg_type)).

% Aggregation predicates
:- modeb(1, num_element_atoms(+mol, #element, #count)).
:- modeb(1, num_bond_type(+mol, #bond_type, #count)).
:- modeb(1, has_aromatic_atom(+mol)).
:- modeb(1, num_rings_size(+mol, #ring_size, #count)).
:- modeb(1, has_functional_group(+mol, #fg_type)).
:- modeb(1, total_num_atoms(+mol, #count)).
:- modeb(1, total_abs_formal_charge(+mol, #abs_charge_sum)).

% Determination declarations
:- determination(sr_mmp/1, smiles/2).
:- determination(sr_mmp/1, atom/5).
:- determination(sr_mmp/1, bond/4).
:- determination(sr_mmp/1, ring/3).
:- determination(sr_mmp/1, fg/3).
:- determination(sr_mmp/1, num_element_atoms/3).
:- determination(sr_mmp/1, num_bond_type/3).
:- determination(sr_mmp/1, has_aromatic_atom/1).
:- determination(sr_mmp/1, num_rings_size/3).
:- determination(sr_mmp/1, has_functional_group/2).
:- determination(sr_mmp/1, total_num_atoms/2).
:- determination(sr_mmp/1, total_abs_formal_charge/2).