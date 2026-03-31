% Negative test examples: actor-director pairs with no shared test movie.
% Verified: no M in test BK satisfies acted_in(A,M) ∧ directed(D,M).

% matt_damon — directors he didn't work with in test movies
workedUnder(matt_damon, nolan).
workedUnder(matt_damon, scorsese).
workedUnder(matt_damon, fincher).
workedUnder(matt_damon, bigelow).
workedUnder(matt_damon, sofia_coppola).

% jude_law — directors he didn't work with in test movies
workedUnder(jude_law, spielberg).
workedUnder(jude_law, tarantino).
workedUnder(jude_law, fincher).
workedUnder(jude_law, bigelow).

% ralph_fiennes — directors he didn't work with in test movies
workedUnder(ralph_fiennes, spielberg).
workedUnder(ralph_fiennes, scorsese).
workedUnder(ralph_fiennes, fincher).

% natalie_portman — directors she didn't work with in test movies
workedUnder(natalie_portman, spielberg).
workedUnder(natalie_portman, nolan).
workedUnder(natalie_portman, scorsese).
workedUnder(natalie_portman, tarantino).
workedUnder(natalie_portman, fincher).
workedUnder(natalie_portman, bigelow).
