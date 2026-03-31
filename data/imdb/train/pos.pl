% Positive training examples: workedUnder(Actor, Director)
% All verified: acted_in(A,M) ∧ directed(D,M) holds for some M.
%
%   tom_hanks      ← spielberg  (saving_private_ryan, catch_me_if_you_can, schindlers_list)
%   leo_dicaprio   ← scorsese   (the_departed)
%   leo_dicaprio   ← nolan      (inception)
%   leo_dicaprio   ← tarantino  (inglourious_basterds)
%   christian_bale ← nolan      (the_dark_knight)
%   brad_pitt      ← fincher    (fight_club, se7en)
%   brad_pitt      ← tarantino  (inglourious_basterds)
%   robert_deniro  ← scorsese   (goodfellas, casino)
%   john_travolta  ← tarantino  (pulp_fiction)
%   samuel_jackson ← tarantino  (pulp_fiction, inglourious_basterds)
%   uma_thurman    ← tarantino  (pulp_fiction, kill_bill)
%   scarlett_johansson ← sofia_coppola (lost_in_translation)
%   scarlett_johansson ← fincher      (gone_girl)
%   cate_blanchett ← bigelow    (the_hurt_locker, zero_dark_thirty)
%   jodie_foster   ← fincher    (gone_girl)
%   jodie_foster   ← spielberg  (schindlers_list)
%   meryl_streep   ← spielberg  (schindlers_list)
%   meryl_streep   ← sofia_coppola (marie_antoinette)

workedUnder(tom_hanks, spielberg).
workedUnder(leo_dicaprio, scorsese).
workedUnder(leo_dicaprio, nolan).
workedUnder(leo_dicaprio, tarantino).
workedUnder(christian_bale, nolan).
workedUnder(brad_pitt, fincher).
workedUnder(brad_pitt, tarantino).
workedUnder(robert_deniro, scorsese).
workedUnder(john_travolta, tarantino).
workedUnder(samuel_jackson, tarantino).
workedUnder(uma_thurman, tarantino).
workedUnder(scarlett_johansson, sofia_coppola).
workedUnder(scarlett_johansson, fincher).
workedUnder(cate_blanchett, bigelow).
workedUnder(jodie_foster, fincher).
workedUnder(jodie_foster, spielberg).
workedUnder(meryl_streep, spielberg).
workedUnder(meryl_streep, sofia_coppola).
