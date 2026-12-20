# Part E - Serving, MLOps and Responsible AI

## API

`app/main.py` builds a FastAPI application serving the Part B models and Part D support assistant behind one endpoint surface:

- `GET /` — welcome message
- `GET /health` — `{"status": "ok"}`
- `GET /info` — model names, versions, feature lists
- `POST /predict/eta` — returns `eta_minutes` and `model_version`
- `POST /predict/cancel-risk` — returns `cancel_probability`, `flag` (using the saved threshold), `threshold`, `model_version`
- `POST /support/ask` — returns `answer`, `refused`, `sources` and guardrail decisions; applies the Part D input guard, retrieval, threshold guard and output guard

Request bodies are validated with Pydantic (`items >= 1`, `weather` restricted to `clear/rain/heavy_rain`, etc.). Invalid bodies return HTTP 422. Models are loaded once at start-up from `models/`. Both saved pipelines (`models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`) embed `build_features` as their first step through `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, so training-set restaurant frequency counts live inside the saved pipeline and are never recomputed from request data — eliminating training-serving skew.

Verification (`tests/api_checks.py`, FastAPI TestClient):
- all endpoints return 200 for valid input
- an invalid body (`items == 0`) returns 422
- for five rows of `data/test.csv` with no missing value in any column the API uses, the API's ETA and cancel probability equal the offline pipeline output to within 1e-9
- an injection attempt to `/support/ask` is refused

## Packaging

- `requirements.txt`: pinned versions including all packages in the dependency table (NumPy, pandas, SciPy, scikit-learn, imbalanced-learn, XGBoost, SHAP, PyTorch CPU build, joblib, FastAPI, Uvicorn, Pydantic, httpx, chromadb, rank-bm25, sentence-transformers, transformers)
- `.gitignore`: excludes `__pycache__/`, `*.py[cod]`, `.venv/`, `venv/`, `.env`, `chroma_store/`, `logs/predictions.jsonl`
- `.dockerignore`: excludes `.git`, `.venv`, `__pycache__`, `chroma_store`, `logs`
- `Dockerfile`: starts from `python:3.11-slim`, sets `WORKDIR /app`, copies and installs `requirements.txt` before copying code (cached dependency layers), starts Uvicorn on port 8000 with host `0.0.0.0`, adds `--extra-index-url https://download.pytorch.org/whl/cpu` for the CPU-only torch build

## Release gates

`mlops/pipeline_gates.py` implements three gates, each returning pass/fail with reasons, and the script exits non-zero on failure:

1. **Data-quality gate** on `data/train.csv`: no missing values after the pipeline's imputation, exact expected feature count, binary `cancelled` target, no constant feature, minority-class share at least 5 percent.
2. **Model gate**: ETA test RMSE at least 30 percent below baseline; cancel-risk precision-recall AUC at least twice the positive rate; predicted probabilities contain no NaN.
3. **Output gate**: cancel-risk labels only 0 or 1; ETA predictions all positive.

Verification log shows one passing run and one deliberately failing run (a copy of training data with one feature column made constant) with printed reasons.

The 5 percent minority-share threshold is configurable and relaxed for a naturally rare event because a fixed high floor would reject a legitimately rare-positive cancellation dataset; the team tunes it to the observed base rate.

## Structured logging and metrics

Every prediction request writes one JSON line to `logs/predictions.jsonl` with timestamp, model version, endpoint, prediction, a confidence value and latency in milliseconds, and never the raw request body, personal data or any key. `mlops/monitoring.py` maintains a counter (total predictions, total errors), a gauge (share of the last 100 cancel-risk predictions flagged) and a latency distribution.

200 simulated requests through the test client report P50, P95 and P99 latency in milliseconds. The P99 matters more than the average because a small fraction of very slow requests can breach customer-facing SLAs even when the mean latency looks acceptable.

## Drift detection

`mlops/drift.py` computes, for each of six numeric inputs (items, order_value_inr, distance_km, prep_time_min, rider_load, promo_used; missing values ignored), the two-sample Kolmogorov-Smirnov test and the Population Stability Index (10 bins whose edges are the reference quantiles, 1e-4 added to empty bins; PSI summed over bins). Features with few distinct values drop duplicate quantile edges (promo_used collapses to a single bin, PSI 0 by definition). For weather, PSI is computed over categories clear, rain, heavy_rain and missing (missing is its own category; ~193 of 9,568 training rows and ~46 of 2,392 test rows have missing weather).

Reference: `data/train.csv`. Compared with (a) `data/test.csv` (no feature above PSI 0.2) and (b) a shifted copy of the test set where `distance_km` is increased by 4 and rows of every other weather value (including missing) are relabelled `heavy_rain` until `heavy_rain` makes up exactly 25 percent of rows (seed 42). The shifted set shows significant drift (PSI above 0.2) for `distance_km`.

Retraining rule: retrain when any monitored feature shows significant drift (PSI > 0.2) or KS p-value below 0.05 for two consecutive monitoring windows; otherwise continue monitoring.

## Responsible AI

**(i) Fairness.** At the chosen cancel-risk threshold on the test set, per city: selection rate, true-positive rate, false-positive rate and precision; demographic parity difference, equal-opportunity difference and selection ratio (lowest selection rate divided by highest; below 0.80 flagged). Interpretation: small numbers of positives per city make estimates noisy; no city falls below 0.80 selection ratio. Mitigation: calibrate thresholds per city with a cost trade-off (higher threshold in low-base-rate cities reduces false positives at the cost of missed cancellations).

**(ii) Privacy.** Table classifying every column of every generated data file (six CSVs by column, two JSONs by key) as direct identifier, quasi-identifier or non-identifying. Decision: prediction logs should not store identifiers at all (raw request bodies are never logged). Pseudonymisation = reversible replacement of an identifier with a token held in a separate key store; anonymisation = irreversible removal so re-identification is impossible. Logs store neither.

**(iii) Documentation.** `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` each cover intended use, training data, metrics (overall and by segment), limitations and ethical considerations. `docs/decisions.md` holds at least three decision records (context, decision, consequence) and a short risk register.

**(iv) Human oversight.** Policy table mapping three cancel-risk bands (thresholds from the Part B Stage 2 cost sweep) to an action (no action / proactive confirmation message / human support call) with expected orders per 1,000 in each band and the cost implication.

## Version control and README

Commit history on `main` shows at least 12 commits on at least 8 calendar days between 1 and 20 December 2026, each with a meaningful message of at least five words. `README.md` explains the project, layout, exact reproduction commands in order (run from the repository root with `PYTHONPATH=.`) with the one-line result each prints, the free-path choices made (local TF-IDF/stub fallback, TF-IDF embedding fallback, Docker documented but image build not executed here), and how a new engineer runs the API.
