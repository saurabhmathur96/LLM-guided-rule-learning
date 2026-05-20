:- aleph_set(i,2).
:- aleph_set(clauselength,10).

:- modeh(1, drug_drug_cardiovascular_system_disease(+drug, +drug)).

:- modeb(5, drug_protein(+drug, -protein)).
:- modeb(5, drug_disease(+drug, -disease)).
:- modeb(5, drug_sideeffect(+drug, -sideeffect)).

:- modeb(1, disease_protein(+disease, -protein)).

:- modeb(1, protein_function(+protein, -function)).

:- modeb(1, protein_protein_binding(+protein, -protein)).
:- modeb(1, protein_protein_activation(+protein, -protein)).
:- modeb(1, protein_protein_inhibition(+protein, -protein)).
:- modeb(1, protein_protein_catalysis(+protein, -protein)).
:- modeb(1, protein_protein_ptmod(+protein, -protein)).
:- modeb(1, protein_protein_expression(+protein, -protein)).
:- modeb(1, protein_protein_reaction(+protein, -protein)).

:- modeb(1, function_function(+function, -function)).

:- modeb(1, num_common_protein_targets(+drug, +drug, #int)).
:- modeb(1, has_interacting_target_proteins(+drug, +drug)).
:- modeb(1, num_common_diseases(+drug, +drug, #int)).
:- modeb(1, num_common_sideeffects(+drug, +drug, #int)).
:- modeb(1, has_related_protein_functions(+drug, +drug)).
:- modeb(1, num_shared_disease_associated_proteins(+drug, +drug, #int)).
:- modeb(1, num_binding_target_proteins(+drug, +drug, #int)).
:- modeb(1, num_activation_target_proteins(+drug, +drug, #int)).
:- modeb(1, num_inhibition_target_proteins(+drug, +drug, #int)).
:- modeb(1, has_common_disease_protein_function(+drug, +drug)).

:- determination(drug_drug_cardiovascular_system_disease/2, drug_protein/2).
:- determination(drug_drug_cardiovascular_system_disease/2, drug_disease/2).
:- determination(drug_drug_cardiovascular_system_disease/2, drug_sideeffect/2).
:- determination(drug_drug_cardiovascular_system_disease/2, disease_protein/2).
:- determination(drug_drug_cardiovascular_system_disease/2, protein_function/2).
:- determination(drug_drug_cardiovascular_system_disease/2, protein_protein_binding/2).
:- determination(drug_drug_cardiovascular_system_disease/2, protein_protein_activation/2).
:- determination(drug_drug_cardiovascular_system_disease/2, protein_protein_inhibition/2).
:- determination(drug_drug_cardiovascular_system_disease/2, protein_protein_catalysis/2).
:- determination(drug_drug_cardiovascular_system_disease/2, protein_protein_ptmod/2).
:- determination(drug_drug_cardiovascular_system_disease/2, protein_protein_expression/2).
:- determination(drug_drug_cardiovascular_system_disease/2, protein_protein_reaction/2).
:- determination(drug_drug_cardiovascular_system_disease/2, function_function/2).
:- determination(drug_drug_cardiovascular_system_disease/2, num_common_protein_targets/3).
:- determination(drug_drug_cardiovascular_system_disease/2, has_interacting_target_proteins/2).
:- determination(drug_drug_cardiovascular_system_disease/2, num_common_diseases/3).
:- determination(drug_drug_cardiovascular_system_disease/2, num_common_sideeffects/3).
:- determination(drug_drug_cardiovascular_system_disease/2, has_related_protein_functions/2).
:- determination(drug_drug_cardiovascular_system_disease/2, num_shared_disease_associated_proteins/3).
:- determination(drug_drug_cardiovascular_system_disease/2, num_binding_target_proteins/3).
:- determination(drug_drug_cardiovascular_system_disease/2, num_activation_target_proteins/3).
:- determination(drug_drug_cardiovascular_system_disease/2, num_inhibition_target_proteins/3).
:- determination(drug_drug_cardiovascular_system_disease/2, has_common_disease_protein_function/2).