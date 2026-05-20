num_common_proteins(DrugA, DrugB, Count) :- findall(P, (drug_protein(DrugA, P), drug_protein(DrugB, P)), Proteins), length(Proteins, Count).
has_common_protein(DrugA, DrugB) :- drug_protein(DrugA, P), drug_protein(DrugB, P).
num_common_diseases(DrugA, DrugB, Count) :- findall(D, (drug_disease(DrugA, D), drug_disease(DrugB, D)), Diseases), length(Diseases, Count).
has_common_disease(DrugA, DrugB) :- drug_disease(DrugA, D), drug_disease(DrugB, D).
num_common_sideeffects(DrugA, DrugB, Count) :- findall(S, (drug_sideeffect(DrugA, S), drug_sideeffect(DrugB, S)), Sideeffects), length(Sideeffects, Count).
has_common_sideeffect(DrugA, DrugB) :- drug_sideeffect(DrugA, S), drug_sideeffect(DrugB, S).
num_common_protein_functions(DrugA, DrugB, Count) :- setof(F, (drug_protein(DrugA, P1), protein_function(P1, F), drug_protein(DrugB, P2), protein_function(P2, F)), CommonFunctions), length(CommonFunctions, Count).
interact_via_proteins_reaction(DrugA, DrugB) :- drug_protein(DrugA, P1), drug_protein(DrugB, P2), (protein_protein_reaction(P1, P2) ; protein_protein_reaction(P2, P1)).