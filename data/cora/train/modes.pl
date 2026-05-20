:- modeh(*, samebib(+paper, +paper)).


:- modeb(*, author(+paper, -auth)).
:- modeb(*, haswordauthor(+auth, #word)).
:- modeb(*, haswordtitle(+title, #word)).
:- modeb(*, haswordvenue(+venue, #word)).
:- modeb(*, title(+paper, -title)).
:- modeb(*, venue(+paper, -venue)).

:- modeb(*, author(-paper, +auth)).
:- modeb(*, haswordauthor(#auth, +word)).
:- modeb(*, haswordtitle(#title, +word)).
:- modeb(*, haswordvenue(#venue, +word)).
:- modeb(*, title(-paper, +title)).
:- modeb(*, venue(-paper, +venue)).

:- determination(samebib/2, author/2).
:- determination(samebib/2, haswordauthor/2).
:- determination(samebib/2, haswordtitle/2).
:- determination(samebib/2, haswordvenue/2).
:- determination(samebib/2, title/2).
:- determination(samebib/2, venue/2).
:- determination(samebib/2, sametitle/2).
:- determination(samebib/2, samevenue/2).
:- determination(samebib/2, sameauthor/2).
