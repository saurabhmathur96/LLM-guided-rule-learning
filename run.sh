rm -rf "data/${1}/model"
mkdir -p "data/${1}/model"

echo "aaaaa" | python gen_lib.py ${1}
python gen_smodes.py ${1} 2>/dev/null
python gen_bc.py ${1} 2>/dev/null
python gen_bc.py ${1} --reverse  2>/dev/null

for i in $(seq 1 11);
do
    echo "aaaa" | python learn.py ${1}  2>/dev/null
done 
