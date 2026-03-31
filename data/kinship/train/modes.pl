% Mode declarations for uncle/2 learning
% + = input (ground), - = output (new variable)

:- modeh(*, uncle(+person, +person)).

:- modeb(*, parent(+person, -person)).
:- modeb(*, parent(-person, +person)).
:- modeb(*, male(+person)).
:- modeb(*, female(+person)).
:- modeb(*, sibling(+person, -person)).
:- modeb(*, sibling(-person, +person)).
:- modeb(*, brother(+person, -person)).
:- modeb(*, brother(-person, +person)).
:- modeb(*, sister(+person, -person)).
:- modeb(*, father(+person, -person)).
:- modeb(*, father(-person, +person)).
:- modeb(*, mother(+person, -person)).
:- modeb(*, grandparent(+person, -person)).
:- modeb(*, grandparent(-person, +person)).

:- determination(uncle/2, parent/2).
:- determination(uncle/2, male/1).
:- determination(uncle/2, female/1).
:- determination(uncle/2, sibling/2).
:- determination(uncle/2, brother/2).
:- determination(uncle/2, sister/2).
:- determination(uncle/2, father/2).
:- determination(uncle/2, mother/2).
:- determination(uncle/2, grandparent/2).
