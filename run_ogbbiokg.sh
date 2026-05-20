
# "drug_drug_acquired_metabolic_disease"
# "drug_drug_bacterial_infectious_disease" 
# "drug_drug_benign_neoplasm" - timeout
for name in  "drug_drug_cancer" "drug_drug_cardiovascular_system_disease" "drug_drug_chromosomal_disease" "drug_drug_cognitive_disorder" "drug_drug_cryptorchidism" "drug_drug_developmental_disorder_of_mental_health" "drug_drug_endocrine_system_disease" "drug_drug_fungal_infectious_disease" "drug_drug_gastrointestinal_system_disease" "drug_drug_hematopoietic_system_disease" "drug_drug_hematopoietic_system_diseases" "drug_drug_hypospadias" "drug_drug_immune_system_disease" "drug_drug_inherited_metabolic_disorder" "drug_drug_integumentary_system_disease" "drug_drug_irritable_bowel_syndrome" "drug_drug_monogenic_disease" "drug_drug_musculoskeletal_system_disease" "drug_drug_nervous_system_disease" "drug_drug_orofacial_cleft" "drug_drug_parasitic_infectious_disease" "drug_drug_personality_disorder" "drug_drug_polycystic_ovary_syndrome" "drug_drug_pre_malignant_neoplasm" "drug_drug_psoriatic_arthritis" "drug_drug_reproductive_system_disease" "drug_drug_respiratory_system_disease" "drug_drug_sexual_disorder" "drug_drug_sleep_disorder" "drug_drug_somatoform_disorder" "drug_drug_substance_related_disorder" "drug_drug_thoracic_disease" "drug_drug_urinary_system_disease" "drug_drug_viral_infectious_disease"; do
    bash run.sh $name 
done
