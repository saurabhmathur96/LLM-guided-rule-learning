# GRAIL: Gradient-boosted Rule induction with Adaptive Iterative LLM guidance

GRAIL is a symbolic machine learning system for **relational classification** over Prolog-style background knowledge. It combines functional gradient boosting over first-order logic with an LLM oracle that proposes candidate rules guided by the current model's residuals.

## Overview

At each boosting iteration GRAIL:

1. Computes pseudo-residuals `r_i = y_i - σ(F_{t-1}(x_i))` — the gradient of binary cross-entropy loss.
2. Samples the training examples with the highest residuals and formats their surrounding background knowledge as *bottom clauses* (structured context).
3. Queries an LLM with those bottom clauses to propose `n` candidate first-order logic rules.
4. Evaluates each candidate in Prolog; selects the rule minimising MSE on residuals.
5. Adds the rule to the ensemble with leaf weights `w1 = mean(r_i : rule fires)`, `w0 = mean(r_i : rule does not fire)`.
6. Updates `F_t(x) = F_{t-1}(x) + η · φ_t(x)` and repeats.

The model is a weighted sum of decision stumps parameterised by first-order logic rules:

```
F_T(x) = F_0 + η · Σ_{t=1}^{T} φ_t(x)
P(y=1 | x) = σ(F_T(x))
```

where `F_0 = log(n+ / n-)` is the log-odds prior and `η` is the learning rate.

---

## Table of Contents

- [Architecture](#architecture)
- [Setup](#setup)
- [Datasets](#datasets)
- [Running GRAIL](#running-grail)
- [Running Experiments](#running-experiments)
- [Library Generation](#library-generation)
- [PyKEEN Adapter](#pykeen-adapter)
- [Baselines](#baselines)
- [Results](#results)
- [Configuration Reference](#configuration-reference)
- [Testing](#testing)
- [References](#references)

---

## Architecture

```
LLM-guided-rule-learning/
├── grail/
│   ├── boosting.py       # GRAIL model: boosting loop, rule selection
│   ├── bottom_clauses.py # Aleph-free bottom clause generation (BFS over BK)
│   ├── evaluator.py      # Prolog rule evaluation, leaf weight computation
│   ├── llm.py            # LLM client (Gemini / OpenAI) with structured output
│   ├── metrics.py        # AUC-ROC, AUC-PR, log-loss
│   ├── library.py        # Auxiliary predicate generation + validation
│   ├── pykeen_adapter.py # PyKEEN dataset materialization helper
│   └── config.py         # YAML config schema (Pydantic)
├── baselines/
│   ├── aleph_ilp.py      # Classical ILP: sequential covering + F1 beam search
│   ├── alphailp.py       # Differentiable ILP: clause pool + softmax attention
│   ├── boostsrl.py       # BoostSRL: gradient boosting + MSE beam search
│   ├── neurallp.py       # NeuralLP: chain-of-relation-matrices scoring
│   ├── direct_llm.py     # Direct LLM: no rules, LLM predicts directly
│   ├── one_shot.py       # One-shot: single LLM call + logistic regression
│   └── random_boost.py   # RandomBoost: gradient boosting + random literals
├── scripts/
│   ├── train.py          # GRAIL training loop
│   ├── evaluate.py       # Evaluation on test set
│   ├── run_baseline.py   # Unified baseline runner
│   ├── run_experiments.py  # Batch experiment runner
│   ├── summarize_results.py # Aggregate experiment outputs
│   ├── generate_library.py  # Auxiliary predicate generation
│   ├── prepare_pykeen_dataset.py # PyKEEN → Prolog materialization
│   └── setup_dataset.py    # Bottom clause pre-computation
├── configs/
│   ├── kinship.yaml
│   ├── imdb.yaml
│   ├── mutagen.yaml
│   ├── carcinogenesis.yaml
│   └── uwcse.yaml
├── data/
│   └── <dataset>/
│       ├── train/{bk,pos,neg,modes}.pl
│       ├── test/{bk,pos,neg,modes}.pl
│       ├── model/{pos,neg}_bc.json  # pre-computed bottom clauses
│       └── desc.txt
├── results/
│   └── <dataset>/<method>.json
├── tests/
│   └── test_all.py       # Pytest suite (47 tests)
├── prompt_template.txt   # LLM prompt template
└── lib_prompt_template.txt  # Library-generation prompt template
```

---

## Setup

### Requirements

```bash
pip install numpy scipy scikit-learn pyswip pydantic pyyaml google-generativeai
```

SWI-Prolog must also be installed and accessible in `$PATH`:

```bash
# Ubuntu / Debian
sudo apt-get install swi-prolog

# macOS
brew install swi-prolog
```

### API Key

Create `key.txt` in the project root containing your API key(s).
The loader supports multi-key files like:

```
GEMINI_API_KEY=AIza...
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant...
```

OpenAI and Anthropic are also supported; set `provider: openai|anthropic` and
the `model` in the config.

### Data structure

Each dataset must follow this layout:

```
data/<dataset>/
├── train/
│   ├── bk.pl      # Background knowledge (facts + optional Prolog rules)
│   ├── pos.pl     # Positive training examples
│   ├── neg.pl     # Negative training examples
│   └── modes.pl   # Mode declarations (used by baselines for type info)
├── test/
│   └── (same four files)
├── model/         # Created by setup_dataset.py
│   ├── pos_bc.json
│   └── neg_bc.json
└── desc.txt       # Plain-text dataset description shown to the LLM
```

---

## Datasets

Five benchmark domains are provided, spanning kinship relations, social networks, molecular biology, and academic advising.

### Kinship

**Task:** Predict `uncle(X, Y)` — whether person X is an uncle of person Y.

**Background knowledge:** `male/1`, `female/1`, `parent/2`, plus derived predicates `father/2`, `mother/2`, `sibling/2`, `brother/2`, `sister/2`, `grandparent/2` (defined as Prolog rules).

**Ground-truth rule:**
```prolog
uncle(X, Y) :- parent(P, Y), brother(X, P).
```

**Split:** 15 people per family (English family = train, Italian family = test). 9 positive / 18 negative training examples.

**Origin:** Hinton's kinship dataset [1], a standard benchmark for relational learning systems.

---

### IMDB

**Task:** Predict `workedUnder(A, D)` — whether actor A worked under director D.

**Background knowledge:** `actor/1`, `director/1`, `movie/1`, `acted_in/2`, `directed/2`, `genre/2`, `hasGender/2`.

**Ground-truth rule:**
```prolog
workedUnder(A, D) :- acted_in(A, M), directed(D, M).
```

**Origin:** Adapts the IMDB benchmark used in BoostSRL [4] for relational learning.

---

### Mutagen (Mutagenesis)

**Task:** Predict `active(C)` — whether compound C is mutagenic.

**Background knowledge:** `atm(C, atom, element, type, charge)`, `bond(C, a1, a2, bondtype)`, `lumo/2`, `logp/2`, `ind1/2`, `inda/2`.

**Ground-truth rules:** Structural patterns involving nitro groups, aromatic rings, electron-withdrawing substituents.

**Split:** ~120 train / ~60 test compounds. A standard ILP benchmark since the early 1990s.

**Origin:** Srinivasan et al. [5]. One of the most widely used ILP benchmarks.

---

### Carcinogenesis

**Task:** Predict `carcinogenic(C)` — whether compound C is carcinogenic.

**Background knowledge:** `atm/5`, `bond/4`, `lumo/2`, `logp/2`, plus derived structural features `benzene/2`, `ring_size_6/2`, `ring_size_5/2`, `nitro/2`, `methyl/2`.

**Ground-truth rules:**
```prolog
carcinogenic(X) :- atm(X,_,cl,93,_), benzene(X,_).   % chlorinated aromatics
carcinogenic(X) :- atm(X,A,n,34,_), bond(X,A,B,7), atm(X,B,c,22,_).  % aromatic amines
```

**Split:** ~100 train / ~50 test compounds.

**Origin:** King et al. [6]. A standard ILP benchmark for drug design.

---

### UWCSE (University of Washington CSE)

**Task:** Predict `advisedBy(S, P)` — whether student S is formally advised by professor P.

**Background knowledge:** `professor/1`, `student/1`, `hasPosition/2`, `inPhase/2`, `yearsInProgram/2`, `publication/2`, `taughtBy/3`, `ta/3`, `courseLevel/2`, `tempadvisedBy/2`.

**Ground-truth rules:**
```prolog
advisedBy(X,Y) :- publication(P,X), publication(P,Y), inPhase(X,candidate).
advisedBy(X,Y) :- taughtBy(C,Y,T), ta(C,X,T), inPhase(X,candidate).
advisedBy(X,Y) :- tempadvisedBy(X,Y), inPhase(X,pre_candidate).
```

**Split:** ~35 train / ~18 test positive examples.

**Origin:** Richardson & Domingos [7]. A standard SRL benchmark used in BoostSRL [4] and MLN systems.

---

## Running GRAIL

### Step 1: Pre-compute bottom clauses

```bash
python scripts/setup_dataset.py --config configs/mutagen.yaml
```

This generates `data/mutagen/model/pos_bc.json` and `neg_bc.json` — structured context for the LLM.

### Step 2: Train

```bash
# Train for 10 iterations with inline test evaluation
python scripts/train.py --config configs/mutagen.yaml --iterations 10 --eval

# Resume from checkpoint
python scripts/train.py --config configs/mutagen.yaml --resume

# Override learning rate
python scripts/train.py --config configs/mutagen.yaml --lr 0.05
```

Progress is checkpointed to `data/<dataset>/model/rules.json` after each successful iteration.
Each run also writes `results/<dataset>/config_used.yaml` for reproducibility.

### Step 3: Evaluate

```bash
python scripts/evaluate.py --config configs/mutagen.yaml
```

Writes results to `results/<dataset>/grail.json`.

---

## Running Experiments

Batch runner for full experiment matrices with per-trial outputs:

```bash
# Run all domains/baselines for 5 trials (default)
python scripts/run_experiments.py

# Specific domains + methods
python scripts/run_experiments.py --domains mutagen kinship --baselines grail neurallp

# Parallel trials (default: min(4, CPU count)); use 1 for serial
python scripts/run_experiments.py --jobs 4

# Skip setup/library when already generated
python scripts/run_experiments.py --skip-setup --skip-library
```

Per-trial output layout:
```
experiment_results/<domain>/<method>/trial_<seed>/
├── config_patched.yaml
├── trial_summary.json
├── console.log              # full stdout/stderr for the trial
├── rules.json               # collected rules (if produced)
├── rules_detail.json        # baseline-specific rule dumps
├── llm_prompts/             # exact LLM prompts (if enabled)
└── model/                   # per-trial model dir (GRAIL checkpoints)
```

The runner writes `experiment_results/experiment_manifest.json` and can be summarized via:
```bash
python scripts/summarize_results.py --input experiment_results
```

---

## Library Generation

Auxiliary predicates expand the hypothesis space (optional). Each predicate is
validated for Prolog syntax and runtime executability before being saved.

```bash
# Generate library once per dataset (uses llm.library_prompt_template_file)
python scripts/generate_library.py --config configs/mutagen.yaml

# Skip runtime grounding checks (faster, less safe)
python scripts/generate_library.py --config configs/mutagen.yaml --no-runtime-check
```

Outputs:
- `data/<dataset>/model/lib.json`
- `data/<dataset>/model/lib.pl`

GRAIL will load these automatically unless `--no-library` is passed.

---

## PyKEEN Adapter

Materialize PyKEEN KG datasets into the Prolog format used by GRAIL:

```bash
# List relations for a dataset
python scripts/prepare_pykeen_dataset.py --dataset Nations --list-relations

# Build a dataset for a specific target relation
python scripts/prepare_pykeen_dataset.py \
  --dataset Nations --target-relation commonbloc0

# Restrict background knowledge to a 2-hop subgraph
python scripts/prepare_pykeen_dataset.py \
  --dataset FB15k237 \
  --target-relation /people/person/nationality \
  --max-bk-triples 50000 --subgraph-hops 2
```

This writes `data/<dataset>_<target>/` plus an auto-generated config under `configs/`.
Run `scripts/setup_dataset.py` and `scripts/train.py` on that config as usual.

---

## Baselines

Seven baselines are implemented for comparison. All use the same Prolog evaluation framework and the same train/test splits.

### Running baselines

```bash
python scripts/run_baseline.py --config configs/<dataset>.yaml --baseline <name> [options]
```

---

### AlephILP (`aleph_ilp`)

Classical ILP sequential covering, implementing the core of Aleph [9].

**Algorithm:**
1. **Variable-ization:** Lift ground bottom-clause atoms to variable templates. Head constants become head variables (A, B, …); constants shared across body literals become linking variables (V0, V1, …); singletons become `_`.
2. **Beam search:** Starting from an empty body, greedily add the literal maximising the F1 score `2·tp / (2·tp + fp + fn)`.
3. **Sequential covering:** Learn one rule at a time; remove covered positives; repeat until no positives remain or `max_rules` is reached.
4. **Prediction:** Laplace-smoothed probability `(tp + 1) / (tp + fp + 2)` per rule; uncovered examples fall back to the training prior.

**Options:**
```bash
python scripts/run_baseline.py --config configs/kinship.yaml --baseline aleph_ilp \
  --max-rules 20 --beam-width 5 --max-body-literals 4
```

**Reference:** Muggleton [8], Srinivasan [9].

---

### BoostSRL (`boostsrl`)

Gradient boosting over first-order logic with exhaustive beam search — no LLM required.

**Algorithm:** Identical framework to GRAIL, but the candidate rule generator is replaced with a residual-scored beam search over variable-ized literals from the training bottom clauses. This is the "fully classical" control: same gradient boosting, no LLM.

**Options:**
```bash
python scripts/run_baseline.py --config configs/kinship.yaml --baseline boostsrl \
  --iterations 10 --beam-width 5 --max-body-literals 3
```

**Reference:** Natarajan et al. [4], Khot et al. [10].

---

### AlphaILP (`alphailp`)

Differentiable ILP: a fixed pool of clauses with learned soft attention weights.

**Algorithm (following Shindo et al. [11] §3):**
1. Generate a pool of `K` variable-ized clauses via F1-scored beam search.
2. Build coverage matrix `C ∈ {0,1}^{K×N}`.
3. Learn attention weights `α ∈ R^K` and bias `b` via Adam:
   ```
   P(y=1|x) = σ( softmax(α) · C[:,x] + b )
   Loss = BCE(P, y)
   ```
4. Predict using learned `α` and `b` on test coverage matrix.

**Adaptation:** Boolean coverage (not continuous neural similarity); beam search clause generator (not mode-declaration-based). See module docstring for full discussion.

**Options:**
```bash
python scripts/run_baseline.py --config configs/kinship.yaml --baseline alphailp \
  --pool-size 30 --beam-width 5 --epochs 1000
```

**Reference:** Shindo et al. [11].

---

### NeuralLP (`neurallp`)

Differentiable path-based reasoning via chain-of-relation-matrices scoring.

**Algorithm (following Yang et al. [12] §3):**
1. Parse background knowledge into binary adjacency matrices `R_r ∈ {0,1}^{|E|×|E|}` per relation `r`. Inverse relations are added automatically.
2. Enumerate relation chains `(r1, r2, ..., rL)` of length 1..`max_depth`. Prune chains with zero support.
3. Compute chain scores: for binary target `pred(X, Y)`:
   ```
   score(chain, X, Y) = e_X^T  R_{r1} · R_{r2} · ... · R_{rL}  e_Y
   ```
4. Build binary score matrix `S_bin = (S > 0) ∈ {0,1}^{K×N}`.
5. Learn weights `w ∈ R^K` and bias `b` via L2-regularised logistic regression (Adam):
   ```
   P(y=1|x) = σ( w · S_bin[:,x] + b )
   ```

**Deviation from paper:** The original NeuralLP uses `softmax(α)` attention (constrained non-negative weights). This implementation uses unconstrained logistic regression weights, allowing negative weights for anti-correlated chains and independent gradient flow per chain.

**Options:**
```bash
python scripts/run_baseline.py --config configs/kinship.yaml --baseline neurallp \
  --max-depth 4 --max-chains 500
```

**Reference:** Yang et al. [12].

---

### DirectLLM (`direct_llm`)

Asks the LLM directly for a probability estimate for each example — no rules are learned.

**Paper role:** Upper bound on "raw LLM knowledge." Tests whether GRAIL's iterative rule learning adds value over direct LLM inference.

```bash
python scripts/run_baseline.py --config configs/mutagen.yaml --baseline direct_llm
```

---

### OneShotLLM (`one_shot`)

Single LLM call generates a rule pool; logistic regression learns joint rule weights.

**Algorithm:**
1. Single LLM call proposing `n_rules` rules from uniformly sampled examples.
2. Evaluate all valid rules to build coverage matrix `X ∈ {0,1}^{n×K}`.
3. Fit L2-regularised logistic regression on `X` to learn joint weights.

**Paper role:** Ablates the *iterative boosting* component of GRAIL. If GRAIL outperforms this baseline, residual-guided adaptive rule addition is valuable.

```bash
python scripts/run_baseline.py --config configs/mutagen.yaml --baseline one_shot \
  --n-rules 30
```

---

### RandomBoost (`random_boost`)

Gradient boosting with random literal sampling instead of LLM proposals.

**Algorithm:** Same boosting loop as GRAIL, but candidate rules are formed by randomly sampling `k ∈ {1,2,3}` literals from training bottom clauses.

**Paper role:** Ablates the LLM's contribution. If GRAIL outperforms RandomBoost, the LLM's domain knowledge provides signal beyond random syntactic exploration.

```bash
python scripts/run_baseline.py --config configs/mutagen.yaml --baseline random_boost \
  --iterations 10
```

---

## Results

AUC-ROC on test set. Results shown for the final boosting iteration or, for non-iterative methods, the single result.

| Method | Kinship | IMDB | Mutagen | Carcino. | UWCSE |
|--------|---------|------|---------|----------|-------|
| AlephILP | **1.000** | **1.000** | — | 0.833 | 0.967 |
| BoostSRL | **1.000** | **1.000** | — | — | — |
| AlphaILP | 0.808 | **1.000** | — | — | 0.908 |
| NeuralLP | **1.000** | **1.000** | 0.782 | 0.841 | 0.993 |

> **Note:** Results marked `—` indicate the baseline was not run on that dataset in the current evaluation. The `GRAIL` system results (which require a live LLM API key) are not included in this table as they depend on the LLM provider and are not pre-computed.

---

## Configuration Reference

All configuration is via YAML files in `configs/`. Key parameters:

```yaml
data:
  name: kinship           # Dataset name (used for result paths)
  target: "uncle(A,B)"   # Target predicate with variable slots
  train_dir: data/kinship/train
  test_dir:  data/kinship/test
  desc_file: data/kinship/desc.txt
  model_dir: data/kinship/model

boosting:
  learning_rate: 0.1        # η — shrinkage applied to each rule's contribution
  max_iterations: 10        # Maximum boosting iterations T
  n_candidates: 5           # Rules requested from LLM per iteration
  sample_size: 8            # Bottom clauses shown to LLM (split pos/neg)
  max_retries: 3            # Retries per iteration if no valid rule found
  init_log_odds: true       # F_0 = log(n+/n-) vs F_0 = 0
  allow_duplicates: false   # Reject rules with identical coverage masks
  sampling_strategy: residual  # "residual" (softmax-weighted) or "uniform"

llm:
  provider: gemini          # "gemini" or "openai"
  model: gemini-2.5-flash   # Model ID
  temperature: 0.7
  api_key_file: key.txt     # Path to API key file
  prompt_template_file: prompt_template.txt
  library_prompt_template_file: lib_prompt_template.txt

experiment:
  seed: 42
  output_dir: results
  eval_every: 1             # Evaluate on test set every N iterations
```

---

## Testing

A pytest suite covers all core components:

```bash
# Run all tests
python -m pytest tests/test_all.py -v

# Run a specific test class
python -m pytest tests/test_all.py::TestNeuralLPEndToEnd -v
```

**Test coverage:**
- `grail/evaluator.py`: parse_facts, RuleEvaluator, compute_optimal_leaf_values, compute_metrics
- `grail/bottom_clauses.py`: _parse_pred_arity (including zero-arg), _constants_in, _compute_high_freq_consts
- `baselines/neurallp.py`: _parse_fact, _facts_to_triples, _build_matrices, _score_chain, _train_weights
- `baselines/aleph_ilp.py`: _infer_head, _parse_atom
- End-to-end: AlephILP, AlphaILP, NeuralLP on kinship
- Numerical stability: sigmoid extremes, empty chains, NaN guards

---

## Algorithm Notes

### Leaf weight formula

GRAIL uses the L2-optimal stump leaf value:
```
w1 = mean(r_i : rule fires)
w0 = mean(r_i : rule does not fire)
```

This is the exact minimiser of `Σ_i (r_i - φ(x_i))²` where `φ(x) ∈ {w0, w1}`. It differs from the Newton step used in XGBoost for log-loss (`Σr_i / Σp_i(1-p_i)`). The L2 formula is simpler and sufficient here because the primary challenge is hypothesis generation quality, not leaf optimality.

### Bottom clause generation

GRAIL does not require Aleph. Instead, relevant context is gathered by a two-phase BFS over background knowledge:
- **Phase 1:** Ground-fact BFS starting from the example's constants, using an inverted index for O(hits) lookup.
- **Phase 2:** Prolog queries for predicates defined by rules (e.g. `brother/2 = sibling ∩ male`), materialising derived atoms as ground facts.

### NeuralLP adaptations

NeuralLP [12] was originally designed for knowledge graph link prediction. Adaptations for this codebase:
- Multi-arity predicates decomposed into binary relations:
  - unary `p(X)` becomes `is_p(X, p_true)`;
  - binary `p(X, Y)` stays `p(X, Y)`;
  - arity > 2 becomes a consecutive chain, e.g. `p(A, B, C, D)` becomes
    `p(A, B)`, `p_2(B, C)`, `p_3(C, D)`.
- NeuralLP rule summaries convert decomposed higher-arity chain relations back
  to original predicate arity where metadata is available, e.g. a learned
  `atm -> atm_2` path is printed as an `atm/5` literal/projection instead of
  exposing internal `atm_2/2` relation names.
- Inverse relations automatically added for bidirectional path traversal.
- Chain scores binarised (`S > 0`) to avoid coverage-count normalisation artefacts.
- Softmax attention replaced with unconstrained logistic regression weights for better gradient flow.
- Derived predicates materialised via Prolog before matrix construction.

---

## LLM Prompt Logging

All LLM calls now persist the exact prompt text for later review:

- GRAIL + LLM baselines: `results/<dataset>/llm_prompts/` when run via
  `scripts/train.py` or `scripts/run_baseline.py`.
- Batch runner: `experiment_results/<domain>/<method>/trial_<seed>/llm_prompts/`.
- Library generation: `data/<dataset>/model/llm_prompts/`.

Each file includes a small header with timestamp, provider/model, and prompt size.

---

## References

[1] G.E. Hinton (1986). *Learning distributed representations of concepts.* Proceedings of the 8th Annual Conference of the Cognitive Science Society.

[2] J.H. Friedman (2001). *Greedy function approximation: A gradient boosting machine.* Annals of Statistics 29(5):1189–1232.

[3] T. Chen, C. Guestrin (2016). *XGBoost: A scalable tree boosting system.* KDD 2016.

[4] S. Natarajan, T. Khot, K. Kersting, B. Gutmann, J. Shavlik (2012). *Gradient-based boosting for statistical relational learning: The relational dependency network case.* Machine Learning 86(1):25–56.

[5] A. Srinivasan, R.D. King, S.H. Muggleton, M.J.E. Sternberg (1996). *Carcinogenesis predictions using ILP.* ILP 1996.

[6] R.D. King, S.H. Muggleton, A. Srinivasan, M.J.E. Sternberg (1996). *Structure-activity relationships derived by machine learning: The use of atoms and their bond connectivities to predict mutagenicity by inductive logic programming.* PNAS 93(1):438–442.

[7] M. Richardson, P. Domingos (2006). *Markov logic networks.* Machine Learning 62(1–2):107–136.

[8] S.H. Muggleton (1995). *Inverse entailment and Progol.* New Generation Computing 13(3–4):245–286.

[9] A. Srinivasan (2001). *The Aleph Manual.* Technical Report, Computing Laboratory, University of Oxford.

[10] T. Khot, S. Natarajan, K. Kersting, J. Shavlik (2011). *Learning Markov logic networks via functional gradient boosting.* ICDM 2011.

[11] H. Shindo, V. Pfanschilling, D.S. Dhami, K. Kersting (2022). *αILP: Thinking visual scenes as differentiable logic programs.* Machine Learning 111:1–37.

[12] F. Yang, Z. Yang, W.W. Cohen (2017). *Differentiable learning of logical rules for knowledge base reasoning.* NeurIPS 2017.
