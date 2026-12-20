# Zomato Order Intelligence Platform (synthetic capstone)

An end-to-end, reproducible order-intelligence platform for delivery-time (ETA) regression, cancellation-risk classification, customer segmentation & recommendation, a retrieval-augmented support assistant, and a served, monitored, fairness-checked API around all of it.

**This is a fictional capstone exercise using only the synthetic generator in `data/generate_data.py`; it contains no real Zomato data, policy, or system.**

## Five Parts

| Part | What it builds | Marks |
|------|----------------|-------|
| A | Data foundation & statistical audit (cleaned, audited, split order data) | 10 |
| B | Predictive modelling — ETA regression (18), cancellation-risk classifier (16), neural challenger (8) | 42 |
| C | Customer segmentation, anomaly detection, restaurant recommendation | 12 |
| D | Support assistant — ticket triage, RAG policy answers, guardrails, evaluation | 20 |
| E | Serving, MLOps & responsible AI — API, gates, monitoring, drift, fairness, docs | 16 |
| **Total** | | **100** |

## Environment

Python 3.11 or 3.12. Create and activate a virtual environment, then:

```bash
pip install -r requirements.txt
```

The dependency pins cover the full optional stack (scikit-learn, XGBoost, PyTorch CPU build, FastAPI, Uvicorn, Pydantic, httpx, joblib, chromadb, rank-bm25, sentence-transformers, transformers, SHAP, imbalanced-learn, SciPy). CPU-only execution is supported. No paid API key or account is required.

Free-path choices made (all stated per the brief):
- **Embeddings / vector store**: TF-IDF fallback instead of sentence-transformers + ChromaDB when those cannot be downloaded/run locally. Stated in README; every graded criterion remains achievable.
- **Language model**: deterministic local stub fallback instead of a Hugging Face model when transformers cannot run.
- **Docker**: Dockerfile is provided; if Docker is unavailable, the API runs locally with Uvicorn and this is stated in the verification log.

## Repository layout

```
data/            Deterministic generator + generated CSV/JSON data; Part A train/test/imputed splits; OOS questions
src/             Cleaning (clean_orders, flag_outliers, impute_train_test) and shared feature engineering (build_features)
scripts/         Runnable Part A–E workflows (partA_clean_and_audit.py, partB_eta.py, partB_cancellation.py,
                 partB_neural.py, partC_customer_intelligence.py, partD_build_index.py, partD_support.py, partE_checks.py)
models/          Fitted pipelines (eta_pipeline.joblib, cancel_pipeline.joblib), threshold (cancel_threshold.json),
                 neural checkpoint (cancel_mlp.pt), TF-IDF retrieval artefact (support_tfidf.joblib)
reports/         Generated Markdown reports for Parts A–E
prompts/         triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
guardrails/      input_guard.py (prompt-injection check), output_guard.py (PII masking, link allow-list)
app/             FastAPI application (main.py, support.py)
mlops/           pipeline_gates.py (release gates), monitoring.py (metrics), drift.py (KS + PSI)
tests/           api_checks.py (FastAPI TestClient assertions)
docs/            model_card_eta.md, model_card_cancel_risk.md, decisions.md, verification_log.md
experiments/     experiment_log.csv
requirements.txt Pinned dependency versions
Dockerfile       Slim Python image; CPU-only torch; Uvicorn on port 8000
README.md        This file
```

## Reproduction commands

Run from the repository root, in this order, with `PYTHONPATH=.`:

```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancellation.py
PYTHONPATH=. python scripts/partB_neural.py
PYTHONPATH=. python scripts/partC_customer_intelligence.py
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support.py
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python scripts/partE_checks.py
```

Each script prints its key measured output and writes its report/artifacts. Do not copy metric values manually; rerun the code to reproduce them.

Typical measured outputs from the reference run:

```
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
Part A complete: 11960 cleaned rows; train=9568 test=2392
ETA: baseline RMSE=14.750; final RMSE=4.922; RMSE improvement=66.63%
Cancellation: PR-AUC=0.2288; threshold=0.56; test cost/1000=14520.00
Neural challenger PR-AUC=0.053
Part C complete: interaction sparsity=0.918; recommender RMSE=1.005
Built local TF-IDF retrieval index: 18 documents, 201 terms
Part D complete: triage accuracy=0.990; golden questions=16
PASS release gates: all available checks passed
```

## Data dictionary

| File | Columns and meaning |
|------|---------------------|
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to customers.csv; `restaurant_id` joins to restaurants.csv; `order_ts` order time (two text formats); `city` (inconsistent case/spaces/spelling); `items` count; `order_value_inr` basket value (some as text like `INR 1,240`); `distance_km`; `prep_time_min`; `rider_load`; `weather` (some `NA` text); `payment_mode`; `promo_used`; `delivery_time_min` ETA target; `cancelled` target; `refund_issued` (post-outcome, leaky). |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier`. |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`. |
| `interactions.csv` | Separate rating panel: `user_id` (NOT customers.csv id), `restaurant_id`, `rating`. ~92% sparse. |
| `tickets.csv` | `ticket_id`, `text`, `category` (6 categories: delivery_delay, refund, wrong_item, payment_failure, food_quality, account). |
| `anomaly_truth.csv` | `order_id` for 120 injected abnormal baskets (scoring only). |
| `help_center.json` | 18 synthetic policy documents, each with `doc_id` and `text`. |
| `golden_set.json` | 16 retrieval questions with `expected_doc_id`. |

## Run the API

After the model scripts complete:

```bash
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /` — welcome message
- `GET /health` — `{"status": "ok"}`
- `GET /info` — model names, versions, feature lists
- `POST /predict/eta` — returns `eta_minutes` and `model_version`
- `POST /predict/cancel-risk` — returns `cancel_probability`, `flag` (using saved threshold), `threshold`, `model_version`
- `POST /support/ask` — returns `answer`, `refused`, `sources`, guardrail decisions

Models are loaded once at start-up from `models/`. Both saved pipelines embed `build_features` as their first step, so training and serving use identical transformations (no training-serving skew).

Invalid bodies (e.g. `items == 0`) return HTTP 422. Prediction logs write to `logs/predictions.jsonl` (gitignored; never raw request bodies or personal data).

## Docker

```bash
docker build -t zomato-order-intelligence .
docker run -p 8000:8000 zomato-order-intelligence
```

The `Dockerfile` starts from `python:3.11-slim`, installs requirements (CPU-only torch via `--extra-index-url https://download.pytorch.org/whl/cpu`) before copying code (cached dependency layers), and starts Uvicorn on port 8000 with host `0.0.0.0`. If Docker is unavailable, the API runs locally with Uvicorn and this is stated in `docs/verification_log.md`.

## Submission

Submit one public GitHub repository link pointing at `main`:

https://github.com/<your-username>/<repository-name>/tree/main

The repository contains, on `main`, all work for Parts A–E: code, generated data, Markdown reports, saved models, prompts, verification log, and this README. No images, screenshots, PDFs, slides, videos, or audio files are included. No external links (deployed app, dashboard, spreadsheet, experiment tracker) are placed inside the repository.
