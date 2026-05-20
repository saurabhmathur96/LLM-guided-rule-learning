num_common_target_proteins(DrugA, DrugB, Count) :- setof(P, (drug_protein(DrugA, P), drug_protein(DrugB, P)), Proteins), length(Proteins, Count).
has_common_target_protein(DrugA, DrugB) :- drug_protein(DrugA, P), drug_protein(DrugB, P).
num_common_associated_diseases(DrugA, DrugB, Count) :- setof(D, (drug_disease(DrugA, D), drug_disease(DrugB, D)), Diseases), length(Diseases, Count).
has_common_associated_disease(DrugA, DrugB) :- drug_disease(DrugA, D), drug_disease(DrugB, D).
num_common_side_effects(DrugA, DrugB, Count) :- setof(S, (drug_sideeffect(DrugA, S), drug_sideeffect(DrugB, S)), SideEffects), length(SideEffects, Count).
drug_targets_protein_with_function(Drug, Function) :- drug_protein(Drug, P), protein_function(P, Function).
drug_targets_protein_related_to_disease_of_other_drug(DrugA, DrugB) :- drug_protein(DrugA, P1), disease_protein(D, P1), drug_disease(DrugB, D).
interacting_targets(DrugA, DrugB) :- drug_protein(DrugA, PA), drug_protein(DrugB, PB), (protein_protein_binding(PA, PB) ; protein_protein_binding(PB, PA) ; protein_protein_activation(PA, PB) ; protein_protein_activation(PB, PA) ; protein_protein_inhibition(PA, PB) ; protein_protein_inhibition(PB, PA) ; protein_protein_catalysis(PA, PB) ; protein_protein_catalysis(PB, PA) ; protein_protein_ptmod(PA, PB) ; protein_protein_ptmod(PB, PA) ; protein_protein_expression(PA, PB) ; protein_protein_expression(PB, PA) ; protein_protein_reaction(PA, PB)).
drug_targets_protein_in_disease_pathway(Drug, Disease) :- drug_protein(Drug, P), disease_protein(Disease, P).
drug_targets_protein_with_common_function_with_other_drug(DrugA, DrugB) :- drug_protein(DrugA, PA), protein_function(PA, F), drug_protein(DrugB, PB), protein_function(PB, F).