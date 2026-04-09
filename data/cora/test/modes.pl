:- set(i, 1).
:- modeh(*, samebib(+paper, +paper)).
:- modeh(*, sametitle(+title, +title)).
:- modeh(*, samevenue(+venue, +venue)).
:- modeh(*, sameauthor(+auth, +auth)).

:- modeb(*, author(+paper, -auth)).
:- modeb(*, haswordauthor(+auth, -word)).
:- modeb(*, haswordtitle(+title, -word)).
:- modeb(*, haswordvenue(+venue, -word)).
:- modeb(*, title(+paper, -title)).
:- modeb(*, venue(+paper, -venue)).

:- modeb(*, author(-paper, +auth)).
:- modeb(*, haswordauthor(-auth, +word)).
:- modeb(*, haswordtitle(-title, +word)).
:- modeb(*, haswordvenue(-venue, +word)).
:- modeb(*, title(-paper, +title)).
:- modeb(*, venue(-paper, +venue)).

:- modeb(*, samebib(+paper, +paper)).
:- modeb(*, sametitle(+title, +title)).
:- modeb(*, samevenue(+venue, +venue)).
:- modeb(*, sameauthor(+auth, +auth)).

:- modeb(*, samebib(+paper, -paper)).
:- modeb(*, sametitle(+title, -title)).
:- modeb(*, samevenue(+venue, -venue)).
:- modeb(*, sameauthor(+auth, -auth)).

:- modeb(*, samebib(-paper, +paper)).
:- modeb(*, sametitle(-title, +title)).
:- modeb(*, samevenue(-venue, +venue)).
:- modeb(*, sameauthor(-auth, +auth)).

:- determination(samebib/2, author/2).
:- determination(samebib/2, haswordauthor/2).
:- determination(samebib/2, haswordtitle/2).
:- determination(samebib/2, haswordvenue/2).
:- determination(samebib/2, title/2).
:- determination(samebib/2, venue/2).
:- determination(samebib/2, sametitle/2).
:- determination(samebib/2, samevenue/2).
:- determination(samebib/2, sameauthor/2).

:- determination(sametitle/2, author/2).
:- determination(sametitle/2, haswordauthor/2).
:- determination(sametitle/2, haswordtitle/2).
:- determination(sametitle/2, haswordvenue/2).
:- determination(sametitle/2, title/2).
:- determination(sametitle/2, venue/2).
:- determination(sametitle/2, samebib/2).
:- determination(sametitle/2, samevenue/2).
:- determination(sametitle/2, sameauthor/2).

:- determination(samevenue/2, author/2).
:- determination(samevenue/2, haswordauthor/2).
:- determination(samevenue/2, haswordtitle/2).
:- determination(samevenue/2, haswordvenue/2).
:- determination(samevenue/2, title/2).
:- determination(samevenue/2, venue/2).
:- determination(samevenue/2, samebib/2).
:- determination(samevenue/2, sametitle/2).
:- determination(samevenue/2, sameauthor/2).

:- determination(sameauthor/2, author/2).
:- determination(sameauthor/2, haswordauthor/2).
:- determination(sameauthor/2, haswordtitle/2).
:- determination(sameauthor/2, haswordvenue/2).
:- determination(sameauthor/2, title/2).
:- determination(sameauthor/2, venue/2).
:- determination(sameauthor/2, samebib/2).
:- determination(sameauthor/2, sametitle/2).
:- determination(sameauthor/2, samevenue/2).
