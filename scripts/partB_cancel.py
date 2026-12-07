import pandas as pd,numpy as np,joblib,json
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.metrics import average_precision_score,precision_recall_curve,confusion_matrix,precision_score,recall_score,f1_score,roc_auc_score
from src.features import build_features
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv'); freq=tr.restaurant_id.value_counts().to_dict()
X=tr.drop(columns=['cancelled','delivery_time_min']); y=tr.cancelled; Xt=te.drop(columns=['cancelled','delivery_time_min']); yt=te.cancelled
s=build_features(X,freq); num=s.select_dtypes(include=np.number).columns.tolist(); cat=[c for c in s if c not in num]
pre=ColumnTransformer([('n',Pipeline([('i',SimpleImputer(strategy='median')),('s',StandardScaler())]),num),('c',Pipeline([('i',SimpleImputer(strategy='most_frequent')),('o',OneHotEncoder(handle_unknown='ignore',drop='first'))]),cat)])
model=Pipeline([('features',FunctionTransformer(build_features,kw_args={'freq_counts':freq})),('prep',pre),('clf',LogisticRegression(class_weight='balanced',max_iter=2000))])
cv=StratifiedKFold(5,shuffle=True,random_state=42); oof=cross_val_predict(model,X,y,cv=cv,method='predict_proba')[:,1]
thresholds=np.arange(.05,.951,.01); costs=[]
for t in thresholds:
 p=oof>=t; fn=((y==1)&(~p)).sum(); fp=((y==0)&p).sum(); costs.append((120*fn+15*fp)/len(y)*1000)
th=float(thresholds[int(np.argmin(costs))]); model.fit(X,y); prob=model.predict_proba(Xt)[:,1]; pred=prob>=th
cost=(120*((yt==1)&(~pred)).sum()+15*((yt==0)&pred).sum())/len(yt)*1000
joblib.dump(model,'models/cancel_pipeline.joblib',compress=3); json.dump({'threshold':th,'cost_inr_per_1000_oof':float(min(costs))},open('models/cancel_threshold.json','w'),indent=2)
pr=average_precision_score(yt,prob)
open('reports/partB_cancel_risk.md','w').write(f'''# Cancellation risk\nPositive class: cancelled=1. Train positives: {int(y.sum())}/{len(y)}; test positives: {int(yt.sum())}/{len(yt)}.\n\nOOF cost-selected threshold: {th:.2f}. Test PR-AUC: {pr:.4f}; precision={precision_score(yt,pred,zero_division=0):.4f}; recall={recall_score(yt,pred,zero_division=0):.4f}; F1={f1_score(yt,pred,zero_division=0):.4f}; cost INR/1,000={cost:.2f}.\n\nConfusion matrix:\n\n{confusion_matrix(yt,pred).tolist()}\n\nFalse negative cost INR 120; false positive cost INR 15. Threshold is selected using training out-of-fold probabilities only.\n''')
print(f'Cancellation: PR-AUC={pr:.3f}; threshold={th:.2f}; test cost/1000={cost:.2f}')
