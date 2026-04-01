
:- modeh(*, {target_predicate}(+mol)).

:- modeb(*, has_atom(+mol, #atom_type)).
:- modeb(*, atom_count_geq(+mol, #atom_type, #int)).

:- modeb(*, has_bond_type(+mol, #bond_type)).
:- modeb(*, rotatable_bond_count_geq(+mol, #int)).
:- modeb(*, has_rotatable_bond(+mol)).

:- modeb(*, is_aromatic(+mol)).
:- modeb(*, has_ring_size(+mol, #int)).
:- modeb(*, ring_count_geq(+mol, #int)).
:- modeb(*, has_fused_rings(+mol)).
:- modeb(*, has_heterocycle(+mol, #atom_type)).

:- modeb(*, has_michael_acceptor(+mol)).
:- modeb(*, has_epoxide(+mol)).
:- modeb(*, has_quinone(+mol)).
:- modeb(*, has_phenol(+mol)).

:- determination({target_predicate}/1, has_atom/2).
:- determination({target_predicate}/1, atom_count_geq/3).
:- determination({target_predicate}/1, has_bond_type/2).
:- determination({target_predicate}/1, rotatable_bond_count_geq/2).
:- determination({target_predicate}/1, has_rotatable_bond/1).
:- determination({target_predicate}/1, is_aromatic/1).
:- determination({target_predicate}/1, has_ring_size/2).
:- determination({target_predicate}/1, ring_count_geq/2).
:- determination({target_predicate}/1, has_fused_rings/1).
:- determination({target_predicate}/1, has_heterocycle/2).
:- determination({target_predicate}/1, has_michael_acceptor/1).
:- determination({target_predicate}/1, has_epoxide/1).
:- determination({target_predicate}/1, has_quinone/1).
:- determination({target_predicate}/1, has_phenol/1).