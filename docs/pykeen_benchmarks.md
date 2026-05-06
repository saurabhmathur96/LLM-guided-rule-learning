# PyKEEN Benchmarks

This project supports any PyKEEN dataset via `scripts/prepare_pykeen_dataset.py`.
Below is a suggested benchmark suite that balances interpretability, runtime,
and predictive performance. Each entry includes a recommended target relation
and notes about scale.

## Recommended suite

1. **Nations** — small, fast sanity check
   - Target relation: `commonbloc0` or `treaties`
2. **Kinships** — logic-heavy, interpretable
   - Target relation: `term0` (one of the anonymized kin relations)
3. **UMLS** — biomedical, still small enough for quick baselines
   - Target relation: `causes`
4. **FB15k237** — standard medium-scale KG
   - Target relation: `/people/person/nationality` (or another frequent relation)
5. **WN18RR** — standard medium-scale KG
   - Target relation: `hypernym`
6. **OGBBioKG** — large biomedical KG
   - Target relation: `drug-protein` (primary), `drug-sideeffect` (secondary)

## Configs currently in this repo

These configs already exist under `configs/` and can be used directly:

- `configs/ogbbiokg_drug_protein.yaml`
- `configs/ogbbiokg_drug_sideeffect.yaml`
- `configs/dbpedia50_almamater.yaml` (from a PyKEEN dataset)

For the rest, generate configs with:

```bash
python scripts/prepare_pykeen_dataset.py \
  --dataset Nations \
  --target-relation commonbloc0
```

Then run `scripts/setup_dataset.py` on the generated config.

