import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from scipy import stats
from src.cleaning import clean_orders,flag_outliers,impute_train_test
from pathlib import Path
Path('reports').mkdir(exist_ok=True)
raw=pd.read_csv('data/orders.csv',keep_default_na=False,na_values=[''])
clean=clean_orders(raw,'reports/partA_data_audit.md')
train,test=train_test_split(clean,test_size=.2,random_state=42,stratify=clean.cancelled)
train=train.copy(); test=test.copy(); train,test=flag_outliers(train,test)
train.to_csv('data/train.csv',index=False); test.to_csv('data/test.csv',index=False)
ti,te=impute_train_test(train.copy(),test.copy()); ti.to_csv('data/train_imputed.csv',index=False); te.to_csv('data/test_imputed.csv',index=False)
city=ti.groupby('city').delivery_time_min.apply(lambda s:(s>60).mean()*100)
report=['\n## Cleaned data summary\n',f'Cleaned rows: {len(clean)}', '\n## Missingness and split\n',f'Train: {len(train)}, test: {len(test)}','\n## Percentage of ETA above 60 minutes by city\n',city.to_frame('percent').to_markdown()]
report += ['\n## Descriptive statistics\n',ti[['delivery_time_min','order_value_inr']].agg(['mean','std','skew']).to_markdown()]
for name,fn in [('Shapiro clear/rain',None)]:
    pass
clear=ti.loc[ti.weather=='clear','delivery_time_min'].sample(500,random_state=42); rain=ti.loc[ti.weather=='rain','delivery_time_min'].sample(500,random_state=42)
s1=stats.shapiro(clear); s2=stats.shapiro(rain); testres=stats.mannwhitneyu(clear,rain) if s1.pvalue<.05 or s2.pvalue<.05 else stats.ttest_ind(clear,rain,equal_var=False)
report += ['\n## Hypothesis tests\n',f'- Shapiro clear p={s1.pvalue:.6g}; rain p={s2.pvalue:.6g}.',f'- Clear vs rain statistic={testres.statistic:.6g}, p={testres.pvalue:.6g}.',f'- City ANOVA statistic={stats.f_oneway(*[g.delivery_time_min.values for _,g in ti.groupby("city")]).statistic:.6g}, p={stats.f_oneway(*[g.delivery_time_min.values for _,g in ti.groupby("city")]).pvalue:.6g}.',f'- Payment/cancellation chi-square={stats.chi2_contingency(pd.crosstab(ti.payment_mode,ti.cancelled)).statistic:.6g}, p={stats.chi2_contingency(pd.crosstab(ti.payment_mode,ti.cancelled)).pvalue:.6g}.']
open('reports/partA_data_audit.md','a').write('\n'.join(map(str,report)))
print(f'Part A complete: {len(clean)} cleaned rows; train={len(train)} test={len(test)}')
