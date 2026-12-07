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

## Percentage of ETA above 60 minutes by city

| city      |   percent |
|:----------|----------:|
| Bengaluru |   30.2854 |
| Delhi     |   30.7197 |
| Hyderabad |   29.1979 |
| Mumbai    |   30.1085 |
| Pune      |   30.0204 |

## Descriptive statistics

|      |   delivery_time_min |   order_value_inr |
|:-----|--------------------:|------------------:|
| mean |            53.9166  |         1017.11   |
| std  |            14.5575  |         2708.49   |
| skew |             0.71726 |           10.5778 |

## Hypothesis tests

- Shapiro clear p=2.17467e-09; rain p=9.23174e-06.
- Clear vs rain statistic=89128.5, p=3.99596e-15.
- City ANOVA statistic=0.662207, p=0.618214.
- Payment/cancellation chi-square=182.225, p=2.91723e-39.