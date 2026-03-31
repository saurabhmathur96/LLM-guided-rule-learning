% Negative training examples: actor-director pairs with no shared movie.
% Verified: no M exists such that acted_in(A,M) ∧ directed(D,M).
%
% Covers four failure-mode categories:
%   (a) Actor never appeared in this director's films
%   (b) Wrong genre alignment (actor works in different genre space)
%   (c) Cross-gender director pairings that didn't occur
%   (d) Same-director non-pairings (some actors work with a director's peers
%       but not the director themselves)

% (a) tom_hanks — directors he never worked with
workedUnder(tom_hanks, nolan).
workedUnder(tom_hanks, scorsese).
workedUnder(tom_hanks, tarantino).
workedUnder(tom_hanks, fincher).
workedUnder(tom_hanks, bigelow).

% (b) christian_bale — only worked with nolan in this dataset
workedUnder(christian_bale, spielberg).
workedUnder(christian_bale, scorsese).
workedUnder(christian_bale, tarantino).
workedUnder(christian_bale, fincher).

% (c) robert_deniro — exclusively scorsese in this dataset
workedUnder(robert_deniro, spielberg).
workedUnder(robert_deniro, nolan).
workedUnder(robert_deniro, tarantino).
workedUnder(robert_deniro, fincher).

% (d) john_travolta — exclusively tarantino
workedUnder(john_travolta, spielberg).
workedUnder(john_travolta, nolan).
workedUnder(john_travolta, scorsese).
workedUnder(john_travolta, fincher).

% (e) Female actors — directors they didn't work with
workedUnder(uma_thurman, spielberg).
workedUnder(uma_thurman, nolan).
workedUnder(uma_thurman, fincher).
workedUnder(uma_thurman, bigelow).
workedUnder(meryl_streep, nolan).
workedUnder(meryl_streep, tarantino).
workedUnder(meryl_streep, scorsese).
workedUnder(cate_blanchett, spielberg).
workedUnder(cate_blanchett, tarantino).
workedUnder(cate_blanchett, nolan).
