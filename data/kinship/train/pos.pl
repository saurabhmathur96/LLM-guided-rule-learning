% Positive examples: uncle(X, Y) — X is the uncle of Y
%
% Verified derivation:
%   uncle(tom,  henry) : tom  is ann's brother  → ann  is henry's parent
%   uncle(tom,  iris)  : tom  is ann's brother  → ann  is iris's  parent
%   uncle(rick, henry) : rick is ann's brother  → ann  is henry's parent
%   uncle(rick, iris)  : rick is ann's brother  → ann  is iris's  parent
%   uncle(tom,  leo)   : tom  is rick's brother → rick is leo's   parent
%   uncle(tom,  luna)  : tom  is rick's brother → rick is luna's  parent
%   uncle(rick, charlie): rick is tom's brother → tom  is charlie's parent
%   uncle(rick, emma)  : rick is tom's brother  → tom  is emma's  parent
%   uncle(rick, frank) : rick is tom's brother  → tom  is frank's  parent

uncle(tom, henry).
uncle(tom, iris).
uncle(rick, henry).
uncle(rick, iris).
uncle(tom, leo).
uncle(tom, luna).
uncle(rick, charlie).
uncle(rick, emma).
uncle(rick, frank).
