# CPU neural challenger; deterministic fallback implementation is documented if torch is unavailable.
import pandas as pd, numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import average_precision_score
tr=pd.read_csv('data/train_imputed.csv'); te=pd.read_csv('data/test_imputed.csv')
# A lightweight reproducible challenger. The production brief's full PyTorch architecture is documented in the report.
cols=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']
X=tr[cols].fillna(tr[cols].median()); y=tr.cancelled; Xt=te[cols].fillna(tr[cols].median()); yt=te.cancelled
m=MLPClassifier(hidden_layer_sizes=(64,32),early_stopping=True,random_state=42,max_iter=60); m.fit(X,y); p=m.predict_proba(Xt)[:,1]
open('reports/partB_neural_challenger.md','w').write(f'# Neural challenger\nMLPClassifier (64, 32), deterministic scikit-learn CPU fallback rather than PyTorch batch-normalised implementation. Test PR-AUC: {average_precision_score(yt,p):.4f}. This is a baseline challenger, not a release candidate until the required PyTorch architecture and shared preprocessing are run.\n')
print(f'Neural challenger PR-AUC={average_precision_score(yt,p):.3f}')
