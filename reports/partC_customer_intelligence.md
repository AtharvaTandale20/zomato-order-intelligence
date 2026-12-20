# Customer intelligence
## K-means selection

|   K |     WCSS |      Dunn |
|----:|---------:|----------:|
|   2 | 3587.04  | 0.174048  |
|   3 |  900.643 | 0.334182  |
|   4 |  811.791 | 0.0108421 |
|   5 |  741.751 | 0.0137697 |
|   6 |  702.149 | 0.0281654 |
|   7 |  667.213 | 0.0281654 |

K=3 selected as an interpretable compromise; profiles below.

|   segment |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |   size | action                                  |
|----------:|-----------------:|----------------------:|--------------:|-------------------:|-------:|:----------------------------------------|
|         0 |          5.07598 |               647.268 |      0.150118 |          0.401598  |    338 | Loyalty perks and convenience benefits  |
|         1 |          3.06304 |               280.618 |      0.100843 |          0.0544537 |    842 | Value bundles and targeted promotions   |
|         2 |          9.00789 |               421.314 |      0.45079  |          0.0974194 |    620 | Premium discovery and late-night offers |

PCA explained variance: [0.53411, 0.40457, 0.0337, 0.02762]; components for 95%: 3. Centroids (2D): `[[1.434, 2.2305], [-1.5106, 0.0398], [1.2697, -1.27]]`. PCA is linear and may miss nonlinear structure. It also compresses information, so separated original-space clusters may overlap in two dimensions.

## Anomaly detection

| method           |   flagged |   TP |   precision |   recall |       F1 |
|:-----------------|----------:|-----:|------------:|---------:|---------:|
| z-score          |       120 |  120 |    1        |    1     | 1        |
| IQR              |       156 |  120 |    0.769231 |    1     | 0.869565 |
| Isolation Forest |       120 |  117 |    0.975    |    0.975 | 0.975    |

## Recommender
Sparsity: 0.9179. Global mean RMSE: 1.1751; item-based RMSE: 1.0055. User-based mean-centering, positive cosine neighbours, top 10.
