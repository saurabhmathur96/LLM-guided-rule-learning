# bash run.sh
for name in "nr_ahr" "nr_ar" "nr_ar_lbd" "nr_aromatase" "nr_er" "nr_er_lbd" "nr_ppar_gamma" "sr_are" "sr_atad5" "sr_hse" "sr_mmp" "sr_p53"; do
    echo ${name}
    python eval.py ${name} 2>/dev/null | tail -n 3
done
