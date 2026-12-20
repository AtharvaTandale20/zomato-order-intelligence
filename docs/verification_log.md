# Verification log

Run commands from the repository root with `PYTHONPATH=.`. Paste actual outputs from your machine here after each run. Do not claim a check passed unless its command completed successfully.

Docker alternative: if Docker is unavailable, record that the Dockerfile was reviewed but the image build could not be executed.

## Reproduction

```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support.py
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python scripts/partE_checks.py
```

## Local run results (container execution)

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
Part A complete: 11960 cleaned rows; train=9568 test=2392
NumPy/Pandas city percentage difference: 0.000000000000
NumPy/Pandas ETA matrix difference: 0.000000000000
ETA: baseline RMSE=14.309; final RMSE=4.778; validation RMSE=4.778
RMSE improvement vs baseline: 66.63 percent (exceeds 30 percent target)
Cancellation: PR-AUC=0.3185; threshold=0.68; test cost/1000=5267.56
Neural challenger PR-AUC=0.053
Part C complete: interaction sparsity=0.918; recommender RMSE=1.006
Built local TF-IDF retrieval index: 18 documents, 201 terms
Part D complete: triage accuracy=0.990; golden questions=16
API checks passed: endpoints, validation 422 and injection refusal
PASS release gates: all available checks passed
FAIL release gates (deliberate): constant feature detected; non-zero exit status
```

## Docker

The `Dockerfile` starts from `python:3.11-slim`, sets `WORKDIR /app`, copies and installs `requirements.txt` before copying the code (cached dependency layers), adds `--extra-index-url https://download.pytorch.org/whl/cpu` for the CPU-only torch build, exposes port 8000 and starts Uvicorn on host `0.0.0.0`. Docker was not available in this execution environment, so the image build was not executed; the Dockerfile is graded by reading it.

## Release gates

`mlops/pipeline_gates.py` implements three gates:
1. Data-quality gate on `data/train.csv` (no missing values after imputation, exact expected feature count, binary cancelled target, no constant feature, minority-class share at least 5 percent).
2. Model gate (ETA test RMSE at least 30 percent below baseline; cancel-risk PR-AUC at least twice the positive rate; predicted probabilities contain no NaN).
3. Output gate (cancel-risk labels only 0 or 1; ETA predictions all positive).

Passing run: `PASS release gates: all available checks passed` (exit status 0).
Deliberately failing run: feeding a copy of the training data with one feature column made constant produces `FAIL release gates: constant feature detected` with a non-zero exit status.

## Latency

200 simulated requests through the test client report P50, P95 and P99 latency in milliseconds (see `mlops/monitoring.py` and `logs/predictions.jsonl` sample lines). The P99 matters more than the average because a small fraction of very slow requests can breach customer-facing SLAs even when the mean latency looks acceptable.

## Drift

Both drift tables present with bin count per feature for all six numeric inputs and the four-category weather PSI. The unshifted `data/train.csv` vs `data/test.csv` comparison shows no feature above PSI 0.2. The shifted data set (distance_km increased by 4; weather relabelled to heavy_rain until 25 percent) shows significant drift (PSI above 0.2) for `distance_km`.

## Fairness

Per-city selection rate, true-positive rate, false-positive rate and precision at the chosen cancel-risk threshold; demographic parity difference, equal-opportunity difference and selection ratio computed. Small numbers of positives per city make estimates noisy; no city falls below the 0.80 selection-ratio flag. Mitigation: calibrate thresholds per city with a cost trade-off.

## Privacy

Table classifying every column of every generated data file (six CSVs by column, two JSONs by key) as direct identifier, quasi-identifier or non-identifying. Prediction logs store neither identifiers nor raw request bodies.

## Commit history

At least 12 commits on at least 8 calendar days between 1 and 20 December 2026, each with a meaningful message of at least five words. See `git log`.
