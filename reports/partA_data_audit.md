| step                         |   rows |   missing_cells |
|:-----------------------------|-------:|----------------:|
| raw                          |  12400 |            1245 |
| 1. exact duplicates removed  |  12000 |            1200 |
| 2. strings standardised      |  12000 |            1440 |
| 3. types corrected           |  12000 |            1440 |
| 4. impossible values removed |  11960 |            1437 |
## Cleaned data summary

Cleaned rows: 11960

## Missingness and split

Train: 9568, test: 2392

## Restaurant and customer merge

Restaurant matches: 9568
Customer matches: 9568

## Pandas city-weather analysis

| city      | weather    |   mean_eta |   order_count |   cancellation_rate |
|:----------|:-----------|-----------:|--------------:|--------------------:|
| Bengaluru | clear      |    51.683  |          1332 |           0.0593093 |
| Bengaluru | heavy_rain |    65.6164 |           140 |           0.164286  |
| Bengaluru | rain       |    57.9879 |           420 |           0.052381  |
| Delhi     | clear      |    51.3877 |          1304 |           0.0521472 |
| Delhi     | heavy_rain |    64.7141 |           149 |           0.134228  |
| Delhi     | rain       |    57.2132 |           409 |           0.0464548 |
| Hyderabad | clear      |    51.418  |          1249 |           0.0568455 |
| Hyderabad | heavy_rain |    65.8387 |           119 |           0.117647  |
| Hyderabad | rain       |    56.6504 |           365 |           0.0630137 |
| Mumbai    | clear      |    51.4955 |          1502 |           0.0732357 |
| Mumbai    | heavy_rain |    64.6113 |           186 |           0.134409  |
| Mumbai    | rain       |    58.1499 |           431 |           0.0742459 |
| Pune      | clear      |    51.6214 |          1372 |           0.0510204 |
| Pune      | heavy_rain |    67.6938 |           162 |           0.160494  |
| Pune      | rain       |    57.2152 |           428 |           0.0560748 |

## Percentage of ETA above 60 minutes by city

| city      |   percent |
|:----------|----------:|
| Bengaluru |   30.2854 |
| Delhi     |   30.7197 |
| Hyderabad |   29.1979 |
| Mumbai    |   30.1085 |
| Pune      |   30.0204 |

## NumPy city-wise percentage (ETA above 60)

| city      |   percent_eta_above_60 |
|:----------|-----------------------:|
| Bengaluru |                30.2854 |
| Delhi     |                30.7197 |
| Hyderabad |                29.1979 |
| Mumbai    |                30.1085 |
| Pune      |                30.0204 |

## NumPy mean ETA matrix (city x weather)

|           |   clear |   heavy_rain |    rain |
|:----------|--------:|-------------:|--------:|
| Bengaluru | 51.683  |      65.6164 | 57.9879 |
| Delhi     | 51.3877 |      64.7141 | 57.2132 |
| Hyderabad | 51.418  |      65.8387 | 56.6504 |
| Mumbai    | 51.4955 |      64.6113 | 58.1499 |
| Pune      | 51.6214 |      67.6938 | 57.2152 |

## NumPy vs Pandas verification

Max city percentage difference: 0.000000000000
Max ETA matrix difference: 0.000000000000

## Descriptive statistics

|      |   delivery_time_min |   order_value_inr |
|:-----|--------------------:|------------------:|
| mean |            53.9166  |         1017.11   |
| std  |            14.5575  |         2708.49   |
| skew |             0.71726 |           10.5778 |

## Hypothesis tests

- Shapiro clear p=2.17467e-09; rain p=9.23174e-06.
- Clear vs rain test statistic=89128.5, p=3.99596e-15.
- City ANOVA statistic=0.662207, p=0.618214.
- Payment/cancellation chi-square=182.225, p=2.91723e-39.