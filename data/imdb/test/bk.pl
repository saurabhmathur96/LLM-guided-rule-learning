% ============================================================
% IMDB test background knowledge
%
% Same 7 directors as training.
% New actors: matt_damon, jude_law, ralph_fiennes [male]
%             keira_knightley, natalie_portman     [female]
%
% New movies (7): tests that learned rules generalise to
% unseen actor-movie-director triples.
% ============================================================

% --- Types ---
actor(matt_damon).
actor(jude_law).
actor(ralph_fiennes).
actor(keira_knightley).
actor(natalie_portman).

director(spielberg).
director(nolan).
director(scorsese).
director(tarantino).
director(fincher).
director(bigelow).
director(sofia_coppola).

% --- Gender ---
hasGender(matt_damon, male).
hasGender(jude_law, male).
hasGender(ralph_fiennes, male).
hasGender(keira_knightley, female).
hasGender(natalie_portman, female).

hasGender(spielberg, male).
hasGender(nolan, male).
hasGender(scorsese, male).
hasGender(tarantino, male).
hasGender(fincher, male).
hasGender(bigelow, female).
hasGender(sofia_coppola, female).

% --- Test movies ---
movie(raiders_of_the_lost_ark).
movie(the_prestige).
movie(the_wolf_of_wall_street).
movie(django_unchained).
movie(the_girl_with_the_dragon_tattoo).
movie(point_break).
movie(somewhere).

% --- Genres ---
genre(raiders_of_the_lost_ark, action).
genre(raiders_of_the_lost_ark, adventure).
genre(the_prestige, thriller).
genre(the_prestige, mystery).
genre(the_wolf_of_wall_street, crime).
genre(the_wolf_of_wall_street, drama).
genre(django_unchained, western).
genre(django_unchained, drama).
genre(the_girl_with_the_dragon_tattoo, crime).
genre(the_girl_with_the_dragon_tattoo, mystery).
genre(point_break, action).
genre(point_break, thriller).
genre(somewhere, drama).
genre(somewhere, romance).

% --- Directed ---
directed(spielberg, raiders_of_the_lost_ark).
directed(nolan, the_prestige).
directed(scorsese, the_wolf_of_wall_street).
directed(tarantino, django_unchained).
directed(fincher, the_girl_with_the_dragon_tattoo).
directed(bigelow, point_break).
directed(sofia_coppola, somewhere).

% --- Acted in ---
% matt_damon (spielberg + tarantino)
acted_in(matt_damon, raiders_of_the_lost_ark).
acted_in(matt_damon, django_unchained).

% jude_law (nolan + scorsese)
acted_in(jude_law, the_prestige).
acted_in(jude_law, the_wolf_of_wall_street).

% ralph_fiennes (nolan + tarantino)
acted_in(ralph_fiennes, the_prestige).
acted_in(ralph_fiennes, django_unchained).

% keira_knightley (fincher + bigelow + sofia_coppola)
acted_in(keira_knightley, the_girl_with_the_dragon_tattoo).
acted_in(keira_knightley, point_break).
acted_in(keira_knightley, somewhere).

% natalie_portman (sofia_coppola)
acted_in(natalie_portman, somewhere).
