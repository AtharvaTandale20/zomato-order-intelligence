import pandas as pd, numpy as np, json, sys, os
from sklearn.metrics import mean_squared_error,average_precision_score

def run_gates():
 reasons=[]; train=pd.read_csv('data/train.csv')
 if train.cancelled.nunique()!=2: reasons.append('cancelled target is not binary')
 if train.cancelled.mean()<.05: reasons.append('minority share below configurable 5% floor')
 features=[c for c in ['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used'] if c in train]
 if any(train[c].nunique(dropna=True)<=1 for c in features): reasons.append('constant feature detected')
 if not os.path.exists('models/eta_pipeline.joblib'): reasons.append('ETA model artifact missing')
 if not os.path.exists('models/cancel_pipeline.joblib'): reasons.append('cancellation model artifact missing')
 passed=not reasons
 print(('PASS' if passed else 'FAIL')+' release gates: '+('; '.join(reasons) if reasons else 'all available checks passed'))
 return passed
if __name__=='__main__': sys.exit(0 if run_gates() else 1)
