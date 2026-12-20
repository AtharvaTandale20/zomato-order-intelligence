# Model card: cancellation-risk classifier

## Intended use
Predict the probability that an order will be cancelled at order time, so the operations team can proactively confirm shaky orders. Intended for prioritising low-friction confirmation, not for automatically cancelling orders.

## Training data
Same deterministic synthetic order dataset as the ETA model (seed 2026), using the Part A stratified train/test split. Positive class = `cancelled == 1` (about 6.5 percent, a rare positive class). Class counts reported in `reports/partB_cancel_risk.md`.

## Features
Leak-free feature set: `items`, `order_value_inr`, `distance_km`, `promo_used`, `order_hour`, `order_day_of_week`, `order_month`, `is_weekend`, `city`, `weather`, `payment_mode`. Excluded (leakage register, with evidence): `refund_issued` (post-outcome, known only after cancellation) and `delivery_time_min` (not known at order time). `prep_time_min` and `rider_load` availability decisions stated in the leakage register.

## Metrics
Five approaches compared with stratified 5-fold CV on the training set; best selected by mean cross-validated precision-recall AUC. Test PR-AUC 0.3185; cost-selected threshold 0.68 saved in `models/cancel_threshold.json`. Test cost INR 5,267.56 per 1,000 orders; confusion matrix, precision, recall and F1 reported at both the cost-selected threshold and 0.5.

## Limitations
- Rare-event estimates may be poorly calibrated; small numbers of positives per city make city-level fairness metrics noisy.
- Synthetic data omits real-world cancellation causes (inventory, rider availability, restaurant closure).
- Threshold is cost-sensitive to the stated INR 120 / INR 15 business costs; revisit if costs change.

## Ethical considerations
- Keep a human in the loop for cancel-risk flags; do not automatically cancel orders on model output alone.
- Audit city-level false-positive and false-negative rates; avoid disproportionate proactive confirmation of orders from any city or customer segment.
