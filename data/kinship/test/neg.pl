% Negative test examples: pairs where uncle/2 does NOT hold.
% Same five failure modes as training negatives.

% (a) Grandparent
uncle(aldo, antonio).
uncle(aldo, vittoria).

% (b) Parent / in-law
uncle(luca, antonio).
uncle(marco, giovanni).
uncle(roberto, antonio).
uncle(roberto, federica).

% (c) Female
uncle(elena, antonio).
uncle(chiara, antonio).

% (d) Cousin
uncle(antonio, vittoria).
uncle(giovanni, niccolo).
uncle(antonio, federica).

% (e) Sibling
uncle(luca, marco).
uncle(vittoria, niccolo).
