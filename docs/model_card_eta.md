# Model card: ETA
- Intended use: estimate delivery duration for operational/customer communication.
- Training data: deterministic synthetic orders generated with seed 2026; stratified train/test split seed 42.
- Metrics: generated in reports/partB_eta_model.md.
- Limitations: synthetic relationships do not represent real delivery operations; prep time and rider load availability must be verified at quote time.
- Ethical considerations: monitor city-level error differences; do not use estimates as guarantees or penalise riders automatically.
