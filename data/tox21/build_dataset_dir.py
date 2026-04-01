import shutil, sys, json, re
from pathlib import Path
import pandas as pd
from pathlib import Path 



split = sys.argv[1]
assert split in ("train", "test")

targets = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", 
    "NR-ER-LBD", "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", 
    "SR-HSE", "SR-MMP", "SR-p53"
]

predicates = [
        "has_atom", "atom_count_geq", "has_bond_type", 
        "rotatable_bond_count_geq", "has_rotatable_bond", 
        "is_aromatic", "has_ring_size", "ring_count_geq", 
        "has_fused_rings", "has_heterocycle", "has_michael_acceptor", 
        "has_epoxide", "has_quinone", "has_phenol"
    ]

def clean_target_name(name):
    """Converts labels like 'NR-AR-LBD' to 'nr_ar_lbd'."""
    # Replace hyphens/special chars with underscores and lowercase
    name = re.sub(r'[^a-zA-Z0-9]', '_', name)
    return name.lower()



def format_arg(val):
    """Wraps non-numeric strings in single quotes for Prolog."""
    val = str(val).strip()
    # If it's a digit (k, count, size), return as is. 
    # Otherwise, wrap in single quotes.
    return val if val.isnumeric() else f"'{val}'"

# 
## Compile background file
with open('bk.pl', 'w') as out_file:
    for pred in predicates:
        filename = Path(f"{pred}.csv")
        
        if filename.exists():
            # Read all as strings to preserve formatting
            df = pd.read_csv(filename, dtype=str)
            
            # Apply quoting logic to each element, then join
            facts = df.apply(
                lambda row: f"{pred}({', '.join(format_arg(x) for x in row)}).", 
                axis=1
            )
            
            out_file.write("\n".join(facts) + "\n")
            print(f"Processed: {filename}")
        else:
            print(f"Skipped: {filename}")

#
## Compile target pos, neg files

# Load data, treat everything as string for consistency
df = pd.read_csv(f'tox21_{split}.csv', dtype=str)


for col in targets:
    pos_facts = []
    neg_facts = []
    predicate = clean_target_name(col)
    
    # Drop NAs for this specific column so we only process known values
    subset = df[['mol_id', col]].dropna()
    
    for _, row in subset.iterrows():
        mol_id = f"'{row['mol_id']}'"
        val = row[col].strip()
        
        # Use float conversion to handle '0.0' or '0'
        try:
            numeric_val = float(val)
            if numeric_val == 1.0:
                pos_facts.append(f"{predicate}({mol_id}).")
            elif numeric_val == 0.0:
                neg_facts.append(f"{predicate}({mol_id}).")
        except ValueError:
            continue # Skip non-numeric values if any remain

    # Write to target-predicate-pos.pl
    with open(f'{predicate}-pos.pl', 'w') as f_pos:
        f_pos.write("\n".join(pos_facts) + "\n")
        
    # Write to target-predicate-neg.pl
    with open(f'{predicate}-neg.pl', 'w') as f_neg:
        f_neg.write("\n".join(neg_facts) + "\n")


#
## move to target specific directories
for t in targets:
    target_name = clean_target_name(t)
    base_path = Path(f"tox21-{target_name}")
    base_path.mkdir(exist_ok=True)

    # copy desc and config
    shutil.copy(f"desc.txt", base_path)
    config = { "target": f"{target_name}(A)", "sample_size": 10 }
    config_path = Path(base_path / "config.json")
    config_path.write_text(json.dumps(config))

    split_path = base_path / split 
    split_path.mkdir(exist_ok=True)
    shutil.move(f"{target_name}-pos.pl", split_path / "pos.pl")
    shutil.move(f"{target_name}-neg.pl", split_path / "neg.pl")
    shutil.copy(f"bk.pl", split_path / "bk.pl")
    modes = Path("modes.pl").read_text().format(target_predicate=target_name)
    modes_path = split_path / "modes.pl"
    modes_path.write_text(modes)

