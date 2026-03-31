% Negative examples: pairs where uncle/2 does NOT hold.
% Covers five failure modes:
%   (a) Grandparent, not uncle       — george/*
%   (b) Parent, not uncle            — tom/own-child, steve/*
%   (c) Female (aunt, not uncle)     — ann/*, diana/*, alice/*
%   (d) Cousin, not uncle            — charlie/henry, henry/leo, etc.
%   (e) Sibling, not uncle           — tom/rick, leo/luna, charlie/frank

% (a) Grandparent
uncle(george, charlie).
uncle(george, henry).
uncle(george, leo).
uncle(george, iris).

% (b) Parent / in-law (no sibling relation to the other parent)
uncle(tom, charlie).
uncle(tom, emma).
uncle(steve, charlie).
uncle(steve, leo).

% (c) Female — structurally correct relation but wrong gender
uncle(ann, charlie).
uncle(ann, leo).
uncle(diana, henry).
uncle(alice, iris).

% (d) Cousin
uncle(charlie, henry).
uncle(henry, leo).
uncle(frank, iris).
uncle(charlie, leo).

% (e) Sibling (same generation, no parent link)
uncle(tom, rick).
uncle(leo, luna).
