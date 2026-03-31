:- modeh(1, advisedBy(+person, +person)).
:- modeb(*, professor(+person)).
:- modeb(*, student(+person)).
:- modeb(*, hasPosition(+person, #position)).
:- modeb(*, inPhase(+person, #phase)).
:- modeb(*, yearsInProgram(+person, #years)).
:- modeb(*, publication(#paper, +person)).
:- modeb(*, taughtBy(#course, +person, #term)).
:- modeb(*, ta(#course, +person, #term)).
:- modeb(*, courseLevel(#course, #level)).
:- modeb(*, tempadvisedBy(+person, +person)).
