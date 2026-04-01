% ============================================================
% Kinship training family — background knowledge
%
% Family structure (English family):
%
%   Generation 1:  george + helen
%   Generation 2:  tom + alice,  ann + steve,  rick + diana
%   Generation 3:  charlie, emma, frank  (tom+alice's children)
%                  henry, iris           (ann+steve's children)
%                  leo, luna             (rick+diana's children)
% ============================================================

% --- Gender ---
male(george).
male(tom).
male(rick).
male(steve).
male(charlie).
male(frank).
male(henry).
male(leo).

female(helen).
female(ann).
female(alice).
female(diana).
female(emma).
female(iris).
female(luna).

% --- Parent facts: parent(Parent, Child) ---
parent(george, tom).
parent(george, ann).
parent(george, rick).
parent(helen, tom).
parent(helen, ann).
parent(helen, rick).

parent(tom, charlie).
parent(tom, emma).
parent(tom, frank).
parent(alice, charlie).
parent(alice, emma).
parent(alice, frank).

parent(ann, henry).
parent(ann, iris).
parent(steve, henry).
parent(steve, iris).

parent(rick, leo).
parent(rick, luna).
parent(diana, leo).
parent(diana, luna).

% --- Derived predicates (intensional background knowledge) ---
father(X, Y)      :- parent(X, Y), male(X).
mother(X, Y)      :- parent(X, Y), female(X).
sibling(X, Y)     :- parent(P, X), parent(P, Y), X \= Y.
brother(X, Y)     :- sibling(X, Y), male(X).
sister(X, Y)      :- sibling(X, Y), female(X).
grandparent(X, Y) :- parent(X, P), parent(P, Y).

% Mode declarations for uncle/2 learning
% + = input (ground), - = output (new variable)

:- modeh(*, uncle(+person, +person)).

:- modeb(*, parent(+person, -person)).
:- modeb(*, parent(-person, +person)).
:- modeb(*, male(+person)).
:- modeb(*, female(+person)).
:- modeb(*, sibling(+person, -person)).
:- modeb(*, sibling(-person, +person)).
:- modeb(*, brother(+person, -person)).
:- modeb(*, brother(-person, +person)).
:- modeb(*, sister(+person, -person)).
:- modeb(*, father(+person, -person)).
:- modeb(*, father(-person, +person)).
:- modeb(*, mother(+person, -person)).
:- modeb(*, grandparent(+person, -person)).
:- modeb(*, grandparent(-person, +person)).

:- determination(uncle/2, parent/2).
:- determination(uncle/2, male/1).
:- determination(uncle/2, female/1).
:- determination(uncle/2, sibling/2).
:- determination(uncle/2, brother/2).
:- determination(uncle/2, sister/2).
:- determination(uncle/2, father/2).
:- determination(uncle/2, mother/2).
:- determination(uncle/2, grandparent/2).
