# ETA model
Target: delivery_time_min; regression; RMSE minutes.

Baseline test RMSE: 14.7496. Final Ridge RMSE: 4.9246; reduction: 66.61%. Validation RMSE: 4.7777.

Chosen parameters: `{'model__alpha': 1}`. Test MAE: 3.5382; R2: 0.8885.

Leakage register: order_id (identifier), cancelled (future outcome), refund_issued (post-outcome), delivery_time_min (target). prep_time_min and rider_load are retained as operational inputs in this exercise; production must confirm availability at quote time.
