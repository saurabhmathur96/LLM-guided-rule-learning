:- aleph_set(i, 2).
:- modeh(*, samebib(+paper, +paper)).
:- modeh(*, sametitle(+title, +title)).
:- modeh(*, samevenue(+venue, +venue)).
:- modeh(*, sameauthor(+auth, +auth)).

:- modeb(2, author(+paper, -auth)).
:- modeb(2, haswordauthor(+auth, -word)).
:- modeb(2, haswordtitle(+title, -word)).
:- modeb(2, haswordvenue(+venue, -word)).
:- modeb(2, title(+paper, -title)).
:- modeb(2, venue(+paper, -venue)).

:- modeb(2, author(-paper, +auth)).
:- modeb(2, haswordauthor(-auth, +word)).
:- modeb(2, haswordtitle(-title, +word)).
:- modeb(2, haswordvenue(-venue, +word)).
:- modeb(2, title(-paper, +title)).
:- modeb(2, venue(-paper, +venue)).

:- modeb(2, samebib(+paper, +paper)).
:- modeb(2, sametitle(+title, +title)).
:- modeb(2, samevenue(+venue, +venue)).
:- modeb(2, sameauthor(+auth, +auth)).

:- modeb(2, samebib(+paper, -paper)).
:- modeb(2, sametitle(+title, -title)).
:- modeb(2, samevenue(+venue, -venue)).
:- modeb(2, sameauthor(+auth, -auth)).

:- modeb(2, samebib(-paper, +paper)).
:- modeb(2, sametitle(-title, +title)).
:- modeb(2, samevenue(-venue, +venue)).
:- modeb(2, sameauthor(-auth, +auth)).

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
