:- modeh(1, {target}(+drug, +drug)).

:- modeb(1, drug_protein(+drug, -protein)).
:- modeb(1, drug_disease(+drug, -disease)).
:- modeb(1, drug_sideeffect(+drug, -sideeffect)).

:- modeb(1, disease_protein(+disease, -protein)).
:- modeb(1, disease_protein(-disease, +protein)).

:- modeb(1, protein_function(+protein, -function)).

:- modeb(1, protein_protein_binding(+protein, -protein)).
:- modeb(1, protein_protein_activation(+protein, -protein)).
:- modeb(1, protein_protein_inhibition(+protein, -protein)).
:- modeb(1, protein_protein_catalysis(+protein, -protein)).
:- modeb(1, protein_protein_ptmod(+protein, -protein)).
:- modeb(1, protein_protein_expression(+protein, -protein)).
:- modeb(1, protein_protein_reaction(+protein, +protein)).

:- modeb(1, function_function(+function, -function)).

:- determination({target}/2, drug_protein/2).
:- determination({target}/2, drug_disease/2).
:- determination({target}/2, drug_sideeffect/2).
:- determination({target}/2, disease_protein/2).
:- determination({target}/2, protein_function/2).
:- determination({target}/2, protein_protein_binding/2).
:- determination({target}/2, protein_protein_activation/2).
:- determination({target}/2, protein_protein_inhibition/2).
:- determination({target}/2, protein_protein_catalysis/2).
:- determination({target}/2, protein_protein_ptmod/2).
:- determination({target}/2, protein_protein_expression/2).
:- determination({target}/2, protein_protein_reaction/2).
:- determination({target}/2, function_function/2).