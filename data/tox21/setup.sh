python split_tox21.py tox21.csv
python atom_predicates.py tox21_train.csv
python bond_predicates.py tox21_train.csv
python ring_predicates.py tox21_train.csv
python functional_group_predicates.py tox21_train.csv
python build_dataset_dir.py train

python atom_predicates.py tox21_test.csv
python bond_predicates.py tox21_test.csv
python ring_predicates.py tox21_test.csv
python functional_group_predicates.py tox21_test.csv
python build_dataset_dir.py test


# cleanup csv files
find . -not -name 'tox21.csv' -type f  -name '*.csv' -exec rm {} \;

# move data directories up a level
find . -maxdepth 1  -type d -name "tox21*" -exec mv -f {} ../ \;