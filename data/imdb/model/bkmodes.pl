% ============================================================
% IMDB training background knowledge
%
% Directors (7):
%   spielberg, nolan, scorsese, tarantino, fincher   [male]
%   bigelow, sofia_coppola                           [female]
%
% Actors (12):
%   tom_hanks, leo_dicaprio, christian_bale,
%   brad_pitt, robert_deniro, john_travolta,
%   samuel_jackson                                    [male]
%   uma_thurman, scarlett_johansson,
%   cate_blanchett, jodie_foster, meryl_streep        [female]
%
% Movies (19) spanning action, crime, drama, history,
%   mystery, romance, scifi, thriller, war
% ============================================================

% --- Types ---
actor(tom_hanks).
actor(leo_dicaprio).
actor(christian_bale).
actor(brad_pitt).
actor(robert_deniro).
actor(john_travolta).
actor(samuel_jackson).
actor(uma_thurman).
actor(scarlett_johansson).
actor(cate_blanchett).
actor(jodie_foster).
actor(meryl_streep).

director(spielberg).
director(nolan).
director(scorsese).
director(tarantino).
director(fincher).
director(bigelow).
director(sofia_coppola).

% --- Gender ---
hasGender(tom_hanks, male).
hasGender(leo_dicaprio, male).
hasGender(christian_bale, male).
hasGender(brad_pitt, male).
hasGender(robert_deniro, male).
hasGender(john_travolta, male).
hasGender(samuel_jackson, male).
hasGender(uma_thurman, female).
hasGender(scarlett_johansson, female).
hasGender(cate_blanchett, female).
hasGender(jodie_foster, female).
hasGender(meryl_streep, female).

hasGender(spielberg, male).
hasGender(nolan, male).
hasGender(scorsese, male).
hasGender(tarantino, male).
hasGender(fincher, male).
hasGender(bigelow, female).
hasGender(sofia_coppola, female).

% --- Movies ---
movie(saving_private_ryan).
movie(catch_me_if_you_can).
movie(schindlers_list).
movie(the_dark_knight).
movie(inception).
movie(memento).
movie(goodfellas).
movie(the_departed).
movie(casino).
movie(pulp_fiction).
movie(kill_bill).
movie(inglourious_basterds).
movie(fight_club).
movie(se7en).
movie(gone_girl).
movie(the_hurt_locker).
movie(zero_dark_thirty).
movie(lost_in_translation).
movie(marie_antoinette).

% --- Genres ---
genre(saving_private_ryan, war).
genre(saving_private_ryan, drama).
genre(catch_me_if_you_can, crime).
genre(catch_me_if_you_can, drama).
genre(schindlers_list, drama).
genre(schindlers_list, history).
genre(the_dark_knight, action).
genre(the_dark_knight, thriller).
genre(inception, scifi).
genre(inception, action).
genre(memento, thriller).
genre(memento, mystery).
genre(goodfellas, crime).
genre(goodfellas, drama).
genre(the_departed, crime).
genre(the_departed, thriller).
genre(casino, crime).
genre(casino, drama).
genre(pulp_fiction, crime).
genre(pulp_fiction, drama).
genre(kill_bill, action).
genre(kill_bill, crime).
genre(inglourious_basterds, war).
genre(inglourious_basterds, drama).
genre(fight_club, thriller).
genre(fight_club, drama).
genre(se7en, crime).
genre(se7en, mystery).
genre(gone_girl, thriller).
genre(gone_girl, mystery).
genre(the_hurt_locker, war).
genre(the_hurt_locker, drama).
genre(zero_dark_thirty, war).
genre(zero_dark_thirty, thriller).
genre(lost_in_translation, drama).
genre(lost_in_translation, romance).
genre(marie_antoinette, drama).
genre(marie_antoinette, history).

% --- Directed ---
directed(spielberg, saving_private_ryan).
directed(spielberg, catch_me_if_you_can).
directed(spielberg, schindlers_list).
directed(nolan, the_dark_knight).
directed(nolan, inception).
directed(nolan, memento).
directed(scorsese, goodfellas).
directed(scorsese, the_departed).
directed(scorsese, casino).
directed(tarantino, pulp_fiction).
directed(tarantino, kill_bill).
directed(tarantino, inglourious_basterds).
directed(fincher, fight_club).
directed(fincher, se7en).
directed(fincher, gone_girl).
directed(bigelow, the_hurt_locker).
directed(bigelow, zero_dark_thirty).
directed(sofia_coppola, lost_in_translation).
directed(sofia_coppola, marie_antoinette).

% --- Acted in ---
% tom_hanks (spielberg)
acted_in(tom_hanks, saving_private_ryan).
acted_in(tom_hanks, catch_me_if_you_can).
acted_in(tom_hanks, schindlers_list).

% leo_dicaprio (scorsese + nolan + tarantino)
acted_in(leo_dicaprio, the_departed).
acted_in(leo_dicaprio, inception).
acted_in(leo_dicaprio, inglourious_basterds).

% christian_bale (nolan)
acted_in(christian_bale, the_dark_knight).
acted_in(christian_bale, memento).

% brad_pitt (fincher + tarantino)
acted_in(brad_pitt, fight_club).
acted_in(brad_pitt, se7en).
acted_in(brad_pitt, inglourious_basterds).

% robert_deniro (scorsese)
acted_in(robert_deniro, goodfellas).
acted_in(robert_deniro, casino).

% john_travolta (tarantino)
acted_in(john_travolta, pulp_fiction).

% samuel_jackson (tarantino)
acted_in(samuel_jackson, pulp_fiction).
acted_in(samuel_jackson, inglourious_basterds).

% uma_thurman (tarantino)
acted_in(uma_thurman, pulp_fiction).
acted_in(uma_thurman, kill_bill).

% scarlett_johansson (sofia_coppola + fincher)
acted_in(scarlett_johansson, lost_in_translation).
acted_in(scarlett_johansson, gone_girl).

% cate_blanchett (bigelow)
acted_in(cate_blanchett, the_hurt_locker).
acted_in(cate_blanchett, zero_dark_thirty).

% jodie_foster (fincher + spielberg)
acted_in(jodie_foster, gone_girl).
acted_in(jodie_foster, schindlers_list).

% meryl_streep (spielberg + sofia_coppola)
acted_in(meryl_streep, schindlers_list).
acted_in(meryl_streep, marie_antoinette).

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
