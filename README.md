# Bakery AIAP Forecasting Pipeline

Run `uv sync` and then `uv run bash run.sh` from the repository root. The
pipeline reads `data/bakery.db` and writes the required `submission.csv` at the
root. `eda.ipynb` contains the executed source-data audit; `report.md` records
the out-of-time metrics and methodology.

The project follows the AIAP Component A layout:

```text
data/bakery.db     # local input; excluded from Git
eda.ipynb          # executed EDA notebook
src/pipeline.py    # deterministic forecasting pipeline
report.md          # validation report
run.sh             # root-level runner
submission.csv     # generated submission
```
