
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from scipy import stats
from src.cleaning import clean_orders, flag_outliers, impute_train_test
from pathlib import Path

Path('reports').mkdir(exist_ok=True)

# 1. Load and clean data
raw = pd.read_csv(
    'data/orders.csv',
    keep_default_na=False,
    na_values=['']
)

clean = clean_orders(raw, 'reports/partA_data_audit.md')

# 2. Train-test split before analysis and imputation
train, test = train_test_split(
    clean,
    test_size=0.2,
    random_state=42,
    stratify=clean.cancelled
)

train = train.copy()
test = test.copy()

# 3. Outlier detection using training data only
train, test = flag_outliers(train, test)

train.to_csv('data/train.csv', index=False)
test.to_csv('data/test.csv', index=False)

# 4. Imputation using training data only
ti, te = impute_train_test(train.copy(), test.copy())

ti.to_csv('data/train_imputed.csv', index=False)
te.to_csv('data/test_imputed.csv', index=False)

# 5. Restaurant and customer data merges
restaurants = pd.read_csv('data/restaurants.csv')
customers = pd.read_csv('data/customers.csv')

enriched = ti.merge(
    restaurants,
    on='restaurant_id',
    how='left',
    indicator='_merge_restaurant',
    validate='many_to_one'
)

enriched = enriched.merge(
    customers.drop(columns=['city']),
    on='customer_id',
    how='left',
    indicator='_merge_customer',
    validate='many_to_one'
)

assert not (enriched['_merge_restaurant'] == 'left_only').any()
assert not (enriched['_merge_customer'] == 'left_only').any()

# 6. Pandas city and weather analysis
city_weather = ti.groupby(['city', 'weather']).agg(
    mean_eta=('delivery_time_min', 'mean'),
    order_count=('order_id', 'count'),
    cancellation_rate=('cancelled', 'mean')
).reset_index()

city = ti.groupby('city').delivery_time_min.apply(
    lambda s: (s > 60).mean() * 100
)

pandas_matrix = ti.pivot_table(
    index='city',
    columns='weather',
    values='delivery_time_min',
    aggfunc='mean'
)

# 7. NumPy calculations and Pandas verification
city_order = sorted(ti['city'].unique())
weather_order = sorted(ti['weather'].unique())

assert len(weather_order) == 3, (
    f'Expected 3 weather categories, found {weather_order}'
)

eta = ti['delivery_time_min'].to_numpy(dtype=float)
cities = ti['city'].to_numpy()
weather = ti['weather'].to_numpy()

numpy_city_pct = np.array([
    (eta[cities == c] > 60).mean() * 100
    for c in city_order
])

numpy_matrix = np.array([
    [
        eta[(cities == c) & (weather == w)].mean()
        for w in weather_order
    ]
    for c in city_order
])

pandas_city_values = city.reindex(city_order).to_numpy()

pandas_matrix_values = pandas_matrix.reindex(
    index=city_order,
    columns=weather_order
).to_numpy()

assert np.allclose(
    numpy_city_pct,
    pandas_city_values,
    atol=1e-6
)

assert np.allclose(
    numpy_matrix,
    pandas_matrix_values,
    atol=1e-6
)

city_diff = np.max(np.abs(numpy_city_pct - pandas_city_values))
matrix_diff = np.max(np.abs(numpy_matrix - pandas_matrix_values))

# 8. Descriptive statistics
report = [
    '\n## Cleaned data summary\n',
    f'Cleaned rows: {len(clean)}',

    '\n## Missingness and split\n',
    f'Train: {len(train)}, test: {len(test)}',

    '\n## Restaurant and customer merge\n',
    f'Restaurant matches: {(enriched["_merge_restaurant"] == "both").sum()}',
    f'Customer matches: {(enriched["_merge_customer"] == "both").sum()}',

    '\n## Pandas city-weather analysis\n',
    city_weather.to_markdown(index=False),

    '\n## Percentage of ETA above 60 minutes by city\n',
    city.to_frame('percent').to_markdown(),

    '\n## NumPy city-wise percentage (ETA above 60)\n',
    pd.DataFrame({
        'city': city_order,
        'percent_eta_above_60': numpy_city_pct
    }).to_markdown(index=False),

    '\n## NumPy mean ETA matrix (city x weather)\n',
    pd.DataFrame(
        numpy_matrix,
        index=city_order,
        columns=weather_order
    ).to_markdown(),

    '\n## NumPy vs Pandas verification\n',
    f'Max city percentage difference: {city_diff:.12f}',
    f'Max ETA matrix difference: {matrix_diff:.12f}',

    '\n## Descriptive statistics\n',
    ti[['delivery_time_min', 'order_value_inr']]
    .agg(['mean', 'std', 'skew'])
    .to_markdown()
]

# 9. Hypothesis tests
clear = ti.loc[
    ti.weather == 'clear', 'delivery_time_min'
].sample(500, random_state=42)

rain = ti.loc[
    ti.weather == 'rain', 'delivery_time_min'
].sample(500, random_state=42)

s1 = stats.shapiro(clear)
s2 = stats.shapiro(rain)

testres = (
    stats.mannwhitneyu(clear, rain)
    if s1.pvalue < 0.05 or s2.pvalue < 0.05
    else stats.ttest_ind(clear, rain, equal_var=False)
)

city_groups = [
    g.delivery_time_min.values
    for _, g in ti.groupby('city')
]

city_test = stats.f_oneway(*city_groups)

payment_table = pd.crosstab(
    ti.payment_mode,
    ti.cancelled
)

chi_result = stats.chi2_contingency(payment_table)

report += [
    '\n## Hypothesis tests\n',
    f'- Shapiro clear p={s1.pvalue:.6g}; rain p={s2.pvalue:.6g}.',
    f'- Clear vs rain test statistic={testres.statistic:.6g}, p={testres.pvalue:.6g}.',
    f'- City ANOVA statistic={city_test.statistic:.6g}, p={city_test.pvalue:.6g}.',
    f'- Payment/cancellation chi-square={chi_result.statistic:.6g}, p={chi_result.pvalue:.6g}.'
]

# 10. Save report and print summary
with open('reports/partA_data_audit.md', 'a', encoding='utf-8') as f:
    f.write('\n'.join(map(str, report)))

print(f'Part A complete: {len(clean)} cleaned rows; train={len(train)} test={len(test)}')
print(f'Restaurant matches: {len(enriched)}')
print(f'Customer matches: {len(enriched)}')
print(f'NumPy/Pandas city percentage difference: {city_diff:.12f}')
print(f'NumPy/Pandas ETA matrix difference: {matrix_diff:.12f}')
