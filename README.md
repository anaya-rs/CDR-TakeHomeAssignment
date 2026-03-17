# Alt Carbon — Take-Home Assignment

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python src/data_quality_analysis.py
python src/cdr_calculation_pipeline.py
```

## Structure

```
data/
  samples.csv          Field collection log (12 synthetic records)
  lab_results.csv      ICP-OES lab results (12 records)
src/
  data_quality_analysis.py     Part 1 — automated quality checks
  cdr_calculation_pipeline.py  Part 2 — CDR calculation pipeline
docs/
  SUBMISSION.md        Part 3 — methodology notes and thinking questions
```

## Results

**Part 1** finds 18 issues across the dataset: 7 critical (guaranteed wrong CDR)
and 11 warnings (suspicious, kept in pipeline). Every planted trap is caught.

**Part 2** produces 2 valid treatment pairs and 2 valid control pairs.

| Metric | Value |
|---|---|
| Valid treatment pairs | 2 / 3 attempted |
| Mean treatment CDR | 57.39 t CO₂/ha |
| Bootstrap 95% CI | [49.02, 65.46] |
| Control CDR | 17.89 t CO₂/ha (elevated — flagged) |
| Net CDR (treatment − control) | 39.49 t CO₂/ha |

Values are high because synthetic data exaggerates element concentrations.
Real ERW deployments produce roughly 0.5–5 t CO₂/ha. The pipeline flags
every pair above 10 t CO₂/ha.