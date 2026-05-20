:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(*, active(+drug)).

:- modeb(*,atm(+drug,-atomid,#element,#int,#charge)).
:- modeb(1,ind1(+drug,#int)).
:- modeb(1,inda(+drug,#int)).
:- modeb(1,lumo(+drug,#energy)).
:- modeb(1,logp(+drug,#hydrophob)).
:- modeb(*,benzene(+drug,-ring)).
:- modeb(*,carbon_5_aromatic_ring(+drug,-ring)).
:- modeb(*,carbon_6_ring(+drug,-ring)).
:- modeb(*,hetero_aromatic_6_ring(+drug,-ring)).
:- modeb(*,hetero_aromatic_5_ring(+drug,-ring)).
:- modeb(*,ring_size_6(+drug,-ring)).
:- modeb(*,ring_size_5(+drug,-ring)).
:- modeb(*,nitro(+drug,-ring)).
:- modeb(*,methyl(+drug,-ring)).
:- modeb(*,anthracene(+drug,-ringlist)).
:- modeb(*,phenanthrene(+drug,-ringlist)).
:- modeb(*,ball3(+drug,-ringlist)).

:- modeb(1,num_atoms(+drug,#count)).
:- modeb(1,has_nitrogen(+drug)).
:- modeb(1,num_benzene_rings(+drug,#count)).
:- modeb(1,has_nitro_group(+drug)).
:- modeb(1,num_double_bonds(+drug,#count)).
:- modeb(1,has_hetero_aromatic_5_ring(+drug)).
:- modeb(1,num_methyl_groups(+drug,#count)).

:- determination(active/1,atm/5).
:- determination(active/1,ind1/2).
:- determination(active/1,inda/2).
:- determination(active/1,lumo/2).
:- determination(active/1,logp/2).
:- determination(active/1,benzene/2).
:- determination(active/1,carbon_5_aromatic_ring/2).
:- determination(active/1,carbon_6_ring/2).
:- determination(active/1,hetero_aromatic_6_ring/2).
:- determination(active/1,hetero_aromatic_5_ring/2).
:- determination(active/1,ring_size_6/2).
:- determination(active/1,ring_size_5/2).
:- determination(active/1,nitro/2).
:- determination(active/1,methyl/2).
:- determination(active/1,anthracene/2).
:- determination(active/1,phenanthrene/2).
:- determination(active/1,ball3/2).
:- determination(active/1,num_atoms/2).
:- determination(active/1,has_nitrogen/1).
:- determination(active/1,num_benzene_rings/2).
:- determination(active/1,has_nitro_group/1).
:- determination(active/1,num_double_bonds/2).
:- determination(active/1,has_hetero_aromatic_5_ring/1).
:- determination(active/1,num_methyl_groups/2).