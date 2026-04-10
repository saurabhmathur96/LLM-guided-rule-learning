# Auxiliary Predicate Generation in GRAIL

## 1. Motivation and Theoretical Context

### The Predicate Invention Problem

Classical ILP systems (Aleph, Metagol, FOIL) learn rules exclusively over the predicates provided in the background knowledge (BK). If the BK contains only base-level binary relations — e.g., `bond(Atom1, Atom2, Type)`, `parent(X, Y)` — the hypothesis space is limited to rules whose body literals are conjunctions of these base predicates. This means that aggregate relational properties, which often carry the most discriminative signal, cannot be expressed directly.

For example, to express "molecule A is active if it has more than 3 nitro groups," a system must either:
1. Have a predefined `num_nitro_groups/2` predicate in the BK (manual feature engineering), or
2. Invent it during the learning process (predicate invention — an open and hard problem in ILP).

Most ILP systems cannot do (2), and (1) requires domain expertise for every new dataset.

### LLM-Guided Predicate Invention

GRAIL's auxiliary predicate generation addresses this gap by using an LLM as a **feature construction oracle**. Given only the domain description and the list of base predicates, the LLM proposes derived Prolog predicates that precompute aggregate, set-theoretic, and path-based features. These are then symbolically validated and made available as additional background knowledge for the subsequent rule learning phase.

This is a form of **LLM-guided predicate invention** — the LLM hypothesises what derived relations would be useful for the target concept, and the symbolic engine verifies their correctness.

## 2. Pipeline Architecture

The auxiliary predicate generation is a **pre-training step** that runs once per dataset, before the gradient boosting loop. The full GRAIL workflow becomes:

```
┌──────────────────────────────────────────────────────────────────┐
│  Phase 0: Dataset Setup                                          │
│  ─ Parse background knowledge (bk.pl)                            │
│  ─ Compute bottom clauses for all training examples              │
│  ─ Store as pos_bc.json, neg_bc.json                             │
└──────────────────────┬───────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│  Phase 1: Auxiliary Predicate Generation  [NEW — OPTIONAL]       │
│                                                                  │
│  Input:                                                          │
│    ─ Background knowledge (bk.pl)                                │
│    ─ Domain description (desc.txt)                               │
│    ─ Target predicate (from config)                              │
│                                                                  │
│  Steps:                                                          │
│    1. Format prompt with domain context + target + BK builtins   │
│    2. LLM proposes 3–10 auxiliary Prolog predicates              │
│    3. Validate each predicate:                                   │
│       a. Syntax check (assertz into BK-loaded Prolog engine)     │
│       b. Runtime check (execute grounding query with timeout)    │
│    4. Save validated predicates as lib.json + lib.pl             │
│                                                                  │
│  Output:                                                         │
│    ─ lib.json (structured metadata for prompt injection)         │
│    ─ lib.pl  (raw Prolog definitions for consult/1)              │
└──────────────────────┬───────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│  Phase 2: Gradient Boosting Rule Learning                        │
│                                                                  │
│  The evaluator loads lib.pl via consult/1, so all learned rules  │
│  can reference auxiliary predicates in their bodies.             │
│                                                                  │
│  The LLM prompt includes a formatted summary of the library, so │
│  the LLM knows which aggregate predicates are available.        │
│                                                                  │
│  for t = 1, ..., T:                                              │
│    1. Compute pseudo-residuals r_i = y_i − σ(F_{t−1}(x_i))     │
│    2. Sample high-residual bottom clauses                        │
│    3. LLM proposes candidate rules (may use library predicates)  │
│    4. Evaluate each candidate in Prolog (library is loaded)      │
│    5. Select rule minimising MSE on residuals                    │
│    6. Update ensemble: F_t = F_{t−1} + η · φ_t                  │
└──────────────────────────────────────────────────────────────────┘
```

The key design decision is that Phase 1 is **optional**. By passing `--no-library` to the training script, the exact same boosting loop runs without library predicates, enabling controlled A/B experiments:

| Condition | Evaluator BK | LLM Prompt | Hypothesis Space |
|---|---|---|---|
| **Without library** | Base predicates only | Base predicates + bottom clauses | Rules over base predicates |
| **With library** | Base predicates + library predicates | Base predicates + bottom clauses + library signatures | Rules over base + library predicates |

## 3. What the LLM is Asked to Generate

The LLM receives a structured prompt (`lib_prompt_template.txt`) containing:

### 3.1 Role and Task

The LLM is cast as an expert in SWI-Prolog and Knowledge Graph reasoning, tasked with defining auxiliary predicates that capture aggregate, set-theoretic, or path-based properties useful for predicting the target.

### 3.2 Domain Context

The natural-language domain description (`desc.txt`) is injected verbatim. This provides the LLM with semantic understanding of what the predicates mean (e.g., that `bond/3` represents chemical bonds, that `parent/2` represents kinship).

### 3.3 Correctness Requirements

Each predicate must:
- Be valid, runnable SWI-Prolog
- Be range-restricted (every variable in the body must be bound before use in arithmetic or comparison)
- Terminate for any binding of input arguments
- Use only base predicates from the BK or previously defined auxiliary predicates from the same output

### 3.4 Design Requirements

Predicates should:
- Be **functional** (single output binding per input combination) to produce a finite, non-redundant set of ground facts
- Cover a **range of feature types**:

| Feature Type | Description | Example |
|---|---|---|
| **Cardinality** | Count of related entities | `num_bonds(Atom, N)` — number of bonds an atom participates in |
| **Set overlap** | Size of intersection between two entity neighborhoods | `num_common_coauthors(A1, A2, N)` — shared collaborators |
| **Existence** | Whether a structural pattern exists | `has_path2(E1, E2)` — is there a length-2 path between entities |
| **Extreme value** | Min/max of some property over related entities | `max_bond_order(Atom, MaxOrder)` — highest bond order |
| **Path** | Reachability or transitive properties | `connected_via(E1, E2, Mid)` — intermediate node on a path |

- NOT be trivially equivalent to a base predicate with one argument fixed

### 3.5 Available Built-ins

The prompt explicitly lists the SWI-Prolog built-ins the LLM may use:
- **Collecting solutions**: `findall/3`, `aggregate_all/3`
- **List/set operations**: `length/2`, `list_to_set/2`, `intersection/3`, `subtract/3`, `union/3`, `include/3`, `exclude/3`, `maplist/2`, `max_member/2`, `min_member/2`
- **Arithmetic**: `is/2`, comparison operators

This is critical because LLMs hallucinate non-existent Prolog built-ins; the whitelist constrains the LLM to only use predicates that actually exist in SWI-Prolog.

### 3.6 Structured Output Schema

The LLM returns a JSON object conforming to a Pydantic schema. Each predicate has six fields:

```json
{
    "predicate":        "Full Prolog predicate definition as a string",
    "signature":        "functor/arity, e.g., num_common_coauthors/3",
    "output_arguments": "Description of each argument position",
    "feature_type":     "cardinality | set_overlap | existence | extreme_value | path",
    "grounding_query":  "Prolog query to generate all ground facts",
    "explanation":      "One sentence on the relational pattern and why it may predict target"
}
```

The `grounding_query` field serves dual purposes: (a) it defines how to materialise the predicate into ground facts, and (b) it is used during validation to test that the predicate actually executes.

## 4. Two-Phase Validation

A crucial contribution over naive LLM-based predicate generation is **two-phase symbolic validation**. LLMs frequently produce syntactically plausible but semantically broken Prolog:

### Phase 1: Syntax Validation (assertz check)

Each predicate definition is passed to `assertz/1` in a Prolog engine that already has the full background knowledge loaded. This catches:
- Malformed Prolog syntax (missing parentheses, bad operator use)
- Obvious type errors

However, `assertz` only **stores** the clause — it does not **execute** the body. A predicate referencing a non-existent functor, using a wrong arity, or containing an infinite loop will pass `assertz` without error.

### Phase 2: Runtime Validation (grounding query execution)

Each predicate's `grounding_query` is actually executed against the BK-loaded Prolog engine, with a configurable timeout (default: 10 seconds). This catches everything that syntax checking misses:

| Failure Mode | Caught by assertz? | Caught by runtime? |
|---|---|---|
| Malformed syntax | Yes | Yes |
| Reference to undefined predicate in body | No | **Yes** |
| Wrong arity for a BK predicate | No | **Yes** |
| Non-termination (infinite recursion) | No | **Yes** (via timeout) |
| Runtime type error (e.g., arithmetic on atom) | No | **Yes** |

The runtime check executes with `maxresult=5` — it only needs to confirm the query produces at least one result without error. This keeps validation fast even for predicates with large extensions.

### Sequential Validation with Accumulation

Predicates are validated **in order**, and each successfully validated predicate is retained in the Prolog engine. This means that predicate N+1 can reference predicate N — matching the LLM prompt's instruction that "later predicates may use previously defined auxiliary predicates from this same output."

For example, the LLM might generate:
1. `common_neighbours(E1, E2, Inter)` — computes the intersection of neighbor sets
2. `num_common_neighbours(E1, E2, N)` — calls `common_neighbours` and counts

Predicate 2 depends on predicate 1. Sequential validation ensures predicate 1 is asserted before predicate 2 is tested.

## 5. Integration with Rule Learning

### 5.1 Evaluator Integration

When the training script detects `lib.pl` in the model directory, it creates the `RuleEvaluator` with `library_path=lib.pl`:

```python
RuleEvaluator(train_facts, library_path="data/mutagen/model/lib.pl")
```

The evaluator calls `prolog.consult(library_path)` **before** asserting the base facts. This makes all auxiliary predicate definitions available as Prolog rules. When a candidate rule like:

```prolog
active(A) :- num_nitro_groups(A, N), N > 2, has_benzene_ring(A).
```

is evaluated via `apply_rule`, the Prolog engine can resolve `num_nitro_groups/2` and `has_benzene_ring/1` because they were loaded from `lib.pl`.

### 5.2 Prompt Integration

The library metadata is formatted for the rule-learning LLM prompt in a **token-efficient** manner. Only three fields per predicate are included:
- **Signature** (e.g., `num_nitro_groups/2`)
- **Predicate definition** (the Prolog code)
- **Explanation** (one-sentence description)

The `grounding_query`, `output_arguments`, and `feature_type` fields are omitted from the prompt — they are not useful for rule generation and would waste tokens.

The formatted library is injected into the rule-learning prompt template via a `{library}` placeholder, appearing between the existing rules and the domain context:

```
### CONSTRAINTS
...
{existing_rules}

### AUXILIARY PREDICATE LIBRARY
The following auxiliary predicates are available in the background knowledge.
You MAY use them in rule bodies:

% num_nitro_groups/2 — Counts nitro groups attached to molecule A
num_nitro_groups(A, N) :- findall(X, nitro(A, X), Xs), length(Xs, N).

% has_benzene_ring/1 — Whether molecule has at least one benzene ring
has_benzene_ring(A) :- ring_size_6(A, _).

### DOMAIN CONTEXT
...
```

This tells the LLM what aggregate predicates exist so it can use them in proposed rules, while the symbolic evaluator can actually execute those predicates.

## 6. Formal Description

Let `B` denote the set of base predicates in the background knowledge, and `T` denote the target predicate. The auxiliary predicate generation step computes:

1. **LLM proposal**: Given domain description `D` and target `T`, the LLM generates a candidate set of auxiliary predicate definitions `L_raw = {l_1, ..., l_k}` where each `l_i` is a Prolog clause defining a new predicate `p_i/a_i` in terms of predicates from `B` or previously defined `{p_j : j < i}`.

2. **Validation**: Each `l_i` is passed through two filters:
   - **Syntax filter** `S(l_i, B)`: returns true iff `assertz(l_i)` succeeds in a Prolog engine loaded with `B`.
   - **Runtime filter** `R(l_i, B, τ)`: returns true iff the grounding query `q_i` produces at least one result within timeout `τ` in the same Prolog engine.
   
   The validated library is `L = {l_i ∈ L_raw : S(l_i, B) ∧ R(l_i, B, τ)}`.

3. **Hypothesis space expansion**: The rule learning phase now searches over rules whose body literals may reference predicates from `B ∪ {p_i/a_i : l_i ∈ L}`, rather than just `B`.

Formally, without library, the hypothesis space is:

```
H = { T(X) :- b_1(X, ...), ..., b_m(X, ...) | b_j ∈ B }
```

With library, it expands to:

```
H' = { T(X) :- c_1(X, ...), ..., c_m(X, ...) | c_j ∈ B ∪ L }
```

Since `L ⊂ H'` but `L ⊄ H`, the library strictly enriches the hypothesis space: `H ⊂ H'`.

## 7. Relationship to Prior Work

| Approach | Predicate Source | Validation | Integration |
|---|---|---|---|
| **Manual feature engineering** | Domain expert writes derived predicates by hand | Expert responsibility | Added to BK before learning |
| **Metagol predicate invention** (Muggleton et al., 2015) | Meta-interpretive learning invents predicates during search | Part of the learning loop | Tight coupling with search |
| **LFIT / δILP** (Evans & Grefenstette, 2018) | Differentiable template instantiation | Gradient-based | End-to-end differentiable |
| **LLM-based (ours)** | LLM proposes predicates from domain understanding | Two-phase symbolic validation (syntax + runtime) | Decoupled pre-training step; validated predicates loaded into evaluator |

Key distinctions:
- Unlike manual engineering, our approach requires **no domain expertise** — the LLM infers what features might be useful from the domain description alone.
- Unlike Metagol, our approach is **decoupled** from the learning loop — library generation is a one-shot pre-processing step, not interleaved with search. This makes it simpler and avoids the combinatorial explosion of interleaved predicate invention.
- Unlike differentiable approaches, our auxiliary predicates are **symbolic and interpretable** — they are valid Prolog definitions that can be inspected, debugged, and reused.

## 8. Experimental Control

The design enables a clean ablation study by running the same boosting configuration with and without library predicates:

```bash
# Condition A: GRAIL with auxiliary predicate library
python scripts/generate_library.py --config configs/mutagen.yaml
python scripts/train.py --config configs/mutagen.yaml --eval

# Condition B: GRAIL without auxiliary predicate library
python scripts/train.py --config configs/mutagen.yaml --eval --no-library
```

Both conditions use identical:
- Boosting hyperparameters (learning rate, iterations, sample size)
- LLM provider and model
- Training/test splits
- Random seed

The only difference is whether `H` or `H'` is available as the hypothesis space. This isolates the effect of LLM-guided predicate invention on rule quality.

## 9. Implementation Files

| File | Role |
|---|---|
| `grail/library.py` | Core module: generation, validation (syntax + runtime), I/O, prompt formatting |
| `lib_prompt_template.txt` | LLM prompt template for proposing auxiliary predicates |
| `scripts/generate_library.py` | CLI entry point (`--config`, `--no-runtime-check`, `--timeout`) |
| `grail/config.py` | `LLMConfig.library_prompt_template_file` field |
| `grail/evaluator.py` | `RuleEvaluator(facts, library_path=...)` — loads library via `consult/1` |
| `grail/llm.py` | `generate_rules(..., library_text=...)` — injects library into rule prompt |
| `grail/boosting.py` | `GRAIL.step(..., library_text=...)` — threads library through boosting loop |
| `scripts/train.py` | `--no-library` flag; auto-detects `lib.json`/`lib.pl` in model directory |
| `prompt_template.txt` | `{library}` placeholder between `{existing_rules}` and `{desc}` |
