num_element_atoms(Mol, Element, Count) :- aggregate_all(count, atom(Mol, _, Element, _, _), Count).
num_bond_type(Mol, BondType, Count) :- aggregate_all(count, bond(Mol, _, _, BondType), Count).
has_aromatic_atom(Mol) :- atom(Mol, _, _, _, true).
num_rings_size(Mol, Size, Count) :- aggregate_all(count, ring(Mol, _, Size), Count).
has_functional_group(Mol, FgType) :- fg(Mol, _, FgType).
total_num_atoms(Mol, Count) :- aggregate_all(count, atom(Mol, _, _, _, _), Count).
total_abs_formal_charge(Mol, AbsChargeSum) :- aggregate_all(sum(AbsCharge), (atom(Mol, _, _, Charge, _), AbsCharge is abs(Charge)), AbsChargeSum).