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
ETA: baseline RMSE=14.750; final RMSE=4.925; validation=4.778
Cancellation: PR-AUC=0.319; threshold=0.68; test cost/1000=5267.56
Neural challenger PR-AUC=0.053
Part C complete: interaction sparsity=0.918; recommender RMSE=1.005
Built local TF-IDF retrieval index: 18 documents, 201 terms
Part D complete: triage accuracy=0.990; golden questions=16
API checks passed: endpoints, validation 422 and injection refusal
PASS release gates: all available checks passed
```

These are actual outputs from the local execution environment for the commands shown. They are not evidence for criteria not implemented in this starter (notably the exact PyTorch challenger, SHAP, cross-encoder, full fairness/privacy audit, 200-request latency run, or commit-history requirement).
