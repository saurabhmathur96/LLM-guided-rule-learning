% ============================================================
% Kinship test family — background knowledge
%
% Family structure (Italian family, isomorphic to training family):
%
%   Generation 1:  aldo + maria
%   Generation 2:  luca + sofia,  elena + roberto,  marco + chiara
%   Generation 3:  antonio, giulia, matteo  (luca+sofia's children)
%                  vittoria, niccolo         (elena+roberto's children)
%                  federica, giovanni        (marco+chiara's children)
% ============================================================

% --- Gender ---
male(aldo).
male(luca).
male(marco).
male(roberto).
male(antonio).
male(matteo).
male(niccolo).
male(giovanni).

female(maria).
female(elena).
female(sofia).
female(chiara).
female(giulia).
female(vittoria).
female(federica).

% --- Parent facts: parent(Parent, Child) ---
parent(aldo, luca).
parent(aldo, elena).
parent(aldo, marco).
parent(maria, luca).
parent(maria, elena).
parent(maria, marco).

parent(luca, antonio).
parent(luca, giulia).
parent(luca, matteo).
parent(sofia, antonio).
parent(sofia, giulia).
parent(sofia, matteo).

parent(elena, vittoria).
parent(elena, niccolo).
parent(roberto, vittoria).
parent(roberto, niccolo).

parent(marco, federica).
parent(marco, giovanni).
parent(chiara, federica).
parent(chiara, giovanni).

% --- Derived predicates (identical rules to training BK) ---
father(X, Y)      :- parent(X, Y), male(X).
mother(X, Y)      :- parent(X, Y), female(X).
sibling(X, Y)     :- parent(P, X), parent(P, Y), X \= Y.
brother(X, Y)     :- sibling(X, Y), male(X).
sister(X, Y)      :- sibling(X, Y), female(X).
grandparent(X, Y) :- parent(X, P), parent(P, Y).
