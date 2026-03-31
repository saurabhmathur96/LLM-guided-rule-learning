:- modeh(*, carcinogenic(+compound)).

:- modeb(*,atm(+compound,-atomid,#element,#int,-charge)).
:- modeb(*,bond(+compound,-atomid,-atomid,#int)).
:- modeb(*,bond(+compound,+atomid,-atomid,#int)).
:- modeb(*,benzene(+compound,-ringlist)).
:- modeb(*,ring_size_6(+compound,-ringlist)).
:- modeb(*,ring_size_5(+compound,-ringlist)).
:- modeb(*,nitro(+compound,-ringlist)).
:- modeb(*,methyl(+compound,-ringlist)).
:- modeb(*,lumo(+compound,-energy)).
:- modeb(*,logp(+compound,-hydrophob)).

:- determination(carcinogenic/1,atm/5).
:- determination(carcinogenic/1,bond/4).
:- determination(carcinogenic/1,benzene/2).
:- determination(carcinogenic/1,ring_size_6/2).
:- determination(carcinogenic/1,ring_size_5/2).
:- determination(carcinogenic/1,nitro/2).
:- determination(carcinogenic/1,methyl/2).
:- determination(carcinogenic/1,lumo/2).
:- determination(carcinogenic/1,logp/2).
