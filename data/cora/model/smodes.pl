:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(*, samebib(+paper, +paper)).

:- modeb(*, author(+paper, -auth)).
:- modeb(1, haswordauthor(+auth, #word)).
:- modeb(1, haswordtitle(+title, #word)).
:- modeb(1, haswordvenue(+venue, #word)).
:- modeb(*, title(+paper, -title)).
:- modeb(*, venue(+paper, -venue)).

:- modeb(1, haswordauthor(#auth, +word)).
:- modeb(1, haswordtitle(#title, +word)).
:- modeb(1, haswordvenue(#venue, +word)).

:- modeb(1, num_common_authors(+paper, +paper, #count)).
:- modeb(1, num_common_title_words(+paper, +paper, #count)).
:- modeb(1, num_common_venue_words(+paper, +paper, #count)).
:- modeb(1, num_common_author_words(+paper, +paper, #count)).
:- modeb(1, has_shared_author(+paper, +paper)).
:- modeb(1, has_shared_title_word(+paper, +paper)).

:- determination(samebib/2, author/2).
:- determination(samebib/2, haswordauthor/2).
:- determination(samebib/2, haswordtitle/2).
:- determination(samebib/2, haswordvenue/2).
:- determination(samebib/2, title/2).
:- determination(samebib/2, venue/2).
:- determination(samebib/2, num_common_authors/3).
:- determination(samebib/2, num_common_title_words/3).
:- determination(samebib/2, num_common_venue_words/3).
:- determination(samebib/2, num_common_author_words/3).
:- determination(samebib/2, has_shared_author/2).
:- determination(samebib/2, has_shared_title_word/2).