% Positive test examples: workedUnder(Actor, Director)
% All verified via acted_in(A,M) ∧ directed(D,M).
%
%   matt_damon      ← spielberg   (raiders_of_the_lost_ark)
%   matt_damon      ← tarantino   (django_unchained)
%   jude_law        ← nolan       (the_prestige)
%   jude_law        ← scorsese    (the_wolf_of_wall_street)
%   ralph_fiennes   ← nolan       (the_prestige)
%   ralph_fiennes   ← tarantino   (django_unchained)
%   keira_knightley ← fincher     (the_girl_with_the_dragon_tattoo)
%   keira_knightley ← bigelow     (point_break)
%   keira_knightley ← sofia_coppola (somewhere)
%   natalie_portman ← sofia_coppola (somewhere)

workedUnder(matt_damon, spielberg).
workedUnder(matt_damon, tarantino).
workedUnder(jude_law, nolan).
workedUnder(jude_law, scorsese).
workedUnder(ralph_fiennes, nolan).
workedUnder(ralph_fiennes, tarantino).
workedUnder(keira_knightley, fincher).
workedUnder(keira_knightley, bigelow).
workedUnder(keira_knightley, sofia_coppola).
workedUnder(natalie_portman, sofia_coppola).
