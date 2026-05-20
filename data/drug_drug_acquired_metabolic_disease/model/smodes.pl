:- set(i,2).
:- set(clauselength,10).

:- modeh(1, drug_drug_acquired_metabolic_disease(+drug, +drug)).

:- modeb(5, drug_protein(+drug, -protein)).
:- modeb(1, drug_disease(+drug, -disease)).
:- modeb(1, drug_sideeffect(+drug, -sideeffect)).
:- modeb(1, disease_protein(+disease, -protein)).
:- modeb(1, protein_function(+protein, -function)).
:- modeb(1, protein_protein_binding(+protein, -protein)).
:- modeb(1, protein_protein_activation(+protein, -protein)).
:- modeb(1, protein_protein_inhibition(+protein, -protein)).
:- modeb(1, protein_protein_catalysis(+protein, -protein)).
:- modeb(1, protein_protein_ptmod(+protein, -protein)).
:- modeb(1, protein_protein_expression(+protein, -protein)).
:- modeb(1, function_function(+function, -function)).

:- modeb(1, num_common_target_proteins(+drug, +drug, #count)).
:- modeb(1, has_common_target_protein(+drug, +drug)).
:- modeb(1, num_common_associated_diseases(+drug, +drug, #count)).
:- modeb(1, has_common_associated_disease(+drug, +drug)).
:- modeb(1, num_common_side_effects(+drug, +drug, #count)).
:- modeb(1, drug_targets_protein_with_function(+drug, -function)).
:- modeb(1, drug_targets_protein_related_to_disease_of_other_drug(+drug, +drug)).
:- modeb(1, interacting_targets(+drug, +drug)).
:- modeb(1, drug_targets_protein_in_disease_pathway(+drug, -disease)).
:- modeb(1, drug_targets_protein_with_common_function_with_other_drug(+drug, +drug)).

:- determination(drug_drug_acquired_metabolic_disease/2, drug_protein/2).
:- determination(drug_drug_acquired_metabolic_disease/2, drug_disease/2).
:- determination(drug_drug_acquired_metabolic_disease/2, drug_sideeffect/2).
:- determination(drug_drug_acquired_metabolic_disease/2, disease_protein/2).
:- determination(drug_drug_acquired_metabolic_disease/2, protein_function/2).
:- determination(drug_drug_acquired_metabolic_disease/2, protein_protein_binding/2).
:- determination(drug_drug_acquired_metabolic_disease/2, protein_protein_activation/2).
:- determination(drug_drug_acquired_metabolic_disease/2, protein_protein_inhibition/2).
:- determination(drug_drug_acquired_metabolic_disease/2, protein_protein_catalysis/2).
:- determination(drug_drug_acquired_metabolic_disease/2, protein_protein_ptmod/2).
:- determination(drug_drug_acquired_metabolic_disease/2, protein_protein_expression/2).
:- determination(drug_drug_acquired_metabolic_disease/2, function_function/2).
:- determination(drug_drug_acquired_metabolic_disease/2, num_common_target_proteins/3).
:- determination(drug_drug_acquired_metabolic_disease/2, has_common_target_protein/2).
:- determination(drug_drug_acquired_metabolic_disease/2, num_common_associated_diseases/3).
:- determination(drug_drug_acquired_metabolic_disease/2, has_common_associated_disease/2).
:- determination(drug_drug_acquired_metabolic_disease/2, num_common_side_effects/3).
:- determination(drug_drug_acquired_metabolic_disease/2, drug_targets_protein_with_function/2).
:- determination(drug_drug_acquired_metabolic_disease/2, drug_targets_protein_related_to_disease_of_other_drug/2).
:- determination(drug_drug_acquired_metabolic_disease/2, interacting_targets/2).
:- determination(drug_drug_acquired_metabolic_disease/2, drug_targets_protein_in_disease_pathway/2).
:- determination(drug_drug_acquired_metabolic_disease/2, drug_targets_protein_with_common_function_with_other_drug/2).