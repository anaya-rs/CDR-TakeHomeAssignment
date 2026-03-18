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
```
