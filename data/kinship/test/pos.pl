% Positive test examples: uncle(X, Y)
%
%   uncle(luca,  vittoria) : luca  is elena's brother → elena  is vittoria's parent
%   uncle(luca,  niccolo)  : luca  is elena's brother → elena  is niccolo's  parent
%   uncle(marco, vittoria) : marco is elena's brother → elena  is vittoria's parent
%   uncle(marco, niccolo)  : marco is elena's brother → elena  is niccolo's  parent
%   uncle(luca,  federica) : luca  is marco's brother → marco  is federica's parent
%   uncle(luca,  giovanni) : luca  is marco's brother → marco  is giovanni's parent
%   uncle(marco, antonio)  : marco is luca's brother  → luca   is antonio's  parent
%   uncle(marco, giulia)   : marco is luca's brother  → luca   is giulia's   parent
%   uncle(marco, matteo)   : marco is luca's brother  → luca   is matteo's   parent

uncle(luca, vittoria).
uncle(luca, niccolo).
uncle(marco, vittoria).
uncle(marco, niccolo).
uncle(luca, federica).
uncle(luca, giovanni).
uncle(marco, antonio).
uncle(marco, giulia).
uncle(marco, matteo).
