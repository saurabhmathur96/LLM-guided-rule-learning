% Mode declarations for workedUnder/2 learning
% + = input (ground), - = output (new variable), # = constant

:- modeh(*, workedUnder(+person, +person)).

:- modeb(*, actor(+person)).
:- modeb(*, director(+person)).
:- modeb(*, acted_in(+person, -movie)).
:- modeb(*, directed(+person, -movie)).
:- modeb(*, directed(-person, +movie)).
:- modeb(*, genre(+movie, #genre)).
:- modeb(*, hasGender(+person, #gender)).
:- modeb(*, movie(+movie)).

:- determination(workedUnder/2, actor/1).
:- determination(workedUnder/2, director/1).
:- determination(workedUnder/2, acted_in/2).
:- determination(workedUnder/2, directed/2).
:- determination(workedUnder/2, genre/2).
:- determination(workedUnder/2, hasGender/2).
:- determination(workedUnder/2, movie/1).
