:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, drug_drug_bacterial_infectious_disease(+drug, +drug)).

:- modeb(5, drug_protein(+drug, -protein)).
:- modeb(1, drug_disease(+drug, -disease)).
:- modeb(1, drug_sideeffect(+drug, -sideeffect)).

:- modeb(5, disease_protein(+disease, -protein)).

:- modeb(1, protein_function(+protein, -function)).

:- modeb(1, num_common_proteins(+drug, +drug, #int)).
:- modeb(1, has_common_protein(+drug, +drug)).
:- modeb(1, num_common_diseases(+drug, +drug, #int)).
:- modeb(1, has_common_disease(+drug, +drug)).
:- modeb(1, num_common_sideeffects(+drug, +drug, #int)).
:- modeb(1, has_common_sideeffect(+drug, +drug)).
:- modeb(1, num_common_protein_functions(+drug, +drug, #int)).
:- modeb(1, interact_via_proteins_reaction(+drug, +drug)).

:- determination(drug_drug_bacterial_infectious_disease/2, drug_protein/2).
:- determination(drug_drug_bacterial_infectious_disease/2, drug_disease/2).
:- determination(drug_drug_bacterial_infectious_disease/2, drug_sideeffect/2).
:- determination(drug_drug_bacterial_infectious_disease/2, disease_protein/2).
:- determination(drug_drug_bacterial_infectious_disease/2, protein_function/2).
:- determination(drug_drug_bacterial_infectious_disease/2, num_common_proteins/3).
:- determination(drug_drug_bacterial_infectious_disease/2, has_common_protein/2).
:- determination(drug_drug_bacterial_infectious_disease/2, num_common_diseases/3).
:- determination(drug_drug_bacterial_infectious_disease/2, has_common_disease/2).
:- determination(drug_drug_bacterial_infectious_disease/2, num_common_sideeffects/3).
:- determination(drug_drug_bacterial_infectious_disease/2, has_common_sideeffect/2).
:- determination(drug_drug_bacterial_infectious_disease/2, num_common_protein_functions/3).
:- determination(drug_drug_bacterial_infectious_disease/2, interact_via_proteins_reaction/2).