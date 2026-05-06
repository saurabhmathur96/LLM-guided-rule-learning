#!/usr/bin/env bash
source activate cirkit310 

set -euo pipefail

# Prepare top-5 relations for a curated PyKEEN benchmark suite.
# Rationale: small+interpretable (Nations, Kinships, UMLS),
# medium KG with cleaner relations (CoDExSmall), and a large biomed KG (OGBBioKG).

DATASETS=(
  # "Nations"
  # "UMLS"
  # "CoDExSmall"
  "OGBBioKG"
  # "Countries"
  # "DB100K"
  # "OpenBioLink"
)

TOP_K="${TOP_K:-5}"
NEG_RATIO="${NEG_RATIO:-2}"
MAX_BK_TRIPLES="${MAX_BK_TRIPLES:-100000}"
SUBGRAPH_HOPS="${SUBGRAPH_HOPS:-10}"

MAX_MODE_RELATIONS="${MAX_MODE_RELATIONS:-100}"
MIN_MODE_SUPPORT="${MIN_MODE_SUPPORT:-1}"

# Learnability filtering — relations below this score are skipped.
# Prevents leaf-node relations (tail entities not in BK) from being selected.
# Set to 0.0 to disable and fall back to pure learnability ranking.
MIN_LEARNABILITY="${MIN_LEARNABILITY:-0.4}"
MIN_POS="${MIN_POS:-10}"

# Parallel scoring workers (speeds up rank_relations on large datasets)
WORKERS="${WORKERS:-1}"

# Optional LLM mode drafting
LLM_MODES="${LLM_MODES:-0}"
LLM_PROVIDER="${LLM_PROVIDER:-gemini}"
LLM_MODEL="${LLM_MODEL:-gemini-2.5-flash}"
LLM_TEMPERATURE="${LLM_TEMPERATURE:-0.2}"
LLM_API_KEY_FILE="${LLM_API_KEY_FILE:-key.txt}"
LLM_MODE_PROMPT="${LLM_MODE_PROMPT:-mode_prompt_template.txt}"
LLM_PROMPT_LOG_DIR="${LLM_PROMPT_LOG_DIR:-}"

for ds in "${DATASETS[@]}"; do
  echo "==> ${ds} (top ${TOP_K} by learnability, min_learnability=${MIN_LEARNABILITY})"
  python scripts/prepare_pykeen_top5.py \
    --dataset "$ds" \
    --top-k "$TOP_K" \
    --min-pos "$MIN_POS" \
    --min-learnability "$MIN_LEARNABILITY" \
    --workers "$WORKERS" \
    --neg-ratio "$NEG_RATIO" \
    --max-bk-triples "$MAX_BK_TRIPLES" \
    --subgraph-hops "$SUBGRAPH_HOPS" \
    --max-mode-relations "$MAX_MODE_RELATIONS" \
    --min-mode-support "$MIN_MODE_SUPPORT" \
    ${LLM_MODES:+--llm-modes} \
    --llm-provider "$LLM_PROVIDER" \
    --llm-model "$LLM_MODEL" \
    --llm-temperature "$LLM_TEMPERATURE" \
    --llm-api-key-file "$LLM_API_KEY_FILE" \
    --llm-mode-prompt "$LLM_MODE_PROMPT" \
    ${LLM_PROMPT_LOG_DIR:+--llm-prompt-log-dir "$LLM_PROMPT_LOG_DIR"}
done

