#!/usr/bin/env bash
set -euo pipefail

# PyKEEN benchmark suite runner.
# Edit CONFIGS and BASELINES to match your available datasets and budget.

CONFIGS=(
  "configs/ogbbiokg_protein_protein_reaction.yaml"
  "configs/ogbbiokg_drug_protein.yaml"
  "configs/ogbbiokg_drug_sideeffect.yaml"
  "configs/dbpedia50_almamater.yaml"
  "configs/nations_embassy.yaml"
  "configs/carcinogenesis.yaml"
  "configs/umls_causes.yaml"
  "configs/uwcse.yaml"
)

BASELINES=(
  # "aleph_ilp"
  # "alphailp"
  "boostsrl"
  # "boosted_rdn"
  "neurallp"
  # "random_boost"
  # "one_shot"
)

RUN_GRAIL="${RUN_GRAIL:-0}"

ITERATIONS="${ITERATIONS:-10}"
BEAM_WIDTH="${BEAM_WIDTH:-5}"
MAX_BODY_LITERALS="${MAX_BODY_LITERALS:-3}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

for cfg in "${CONFIGS[@]}"; do
  if [[ ! -f "$cfg" ]]; then
    echo "Missing config: $cfg" >&2
    continue
  fi
  data_dir=$(python - "$cfg" <<'PY'
import sys, yaml
cfg = sys.argv[1]
with open(cfg, "r") as f:
    raw = yaml.safe_load(f)
print(raw["data"]["model_dir"])
PY
)
  if [[ ! -f "$data_dir/pos_bc.json" || ! -f "$data_dir/neg_bc.json" ]]; then
    echo "==> generating bottom clauses for $cfg"
    python scripts/setup_dataset.py --config "$cfg"
  fi
  if [[ "$RUN_GRAIL" == "1" ]]; then
    echo "==> grail on $cfg"
    python scripts/train.py \
      --config "$cfg" \
      --iterations "$ITERATIONS" \
      --eval \
      ${OUTPUT_DIR:+--output-dir "$OUTPUT_DIR"}
  fi
  for baseline in "${BASELINES[@]}"; do
    echo "==> $baseline on $cfg"
    python scripts/run_baseline.py \
      --config "$cfg" \
      --baseline "$baseline" \
      --iterations "$ITERATIONS" \
      --beam-width "$BEAM_WIDTH" \
      --max-body-literals "$MAX_BODY_LITERALS" \
      ${OUTPUT_DIR:+--output-dir "$OUTPUT_DIR"}
  done
done
