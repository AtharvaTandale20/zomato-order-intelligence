import pandas as pd, numpy as np, hashlib, json, joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler,FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from src.features import build_features
train=pd.read_csv('data/train.csv'); test=pd.read_csv('data/test.csv')
freq=train.restaurant_id.value_counts().to_dict()
X=train.drop(columns=['delivery_time_min','cancelled']); y=train.delivery_time_min
Xt=test.drop(columns=['delivery_time_min','cancelled']); yt=test.delivery_time_min
sample=build_features(X,freq); num=sample.select_dtypes(include=np.number).columns.tolist(); cat=[c for c in sample.columns if c not in num]
pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore',drop='first'))]),cat)])
pipe=Pipeline([('features',FunctionTransformer(build_features,kw_args={'freq_counts':freq})),('prep',pre),('model',Ridge())])
Xtr,Xv,ytr,yv=train_test_split(X,y,test_size=.2,random_state=42)
search=GridSearchCV(pipe,{'model__alpha':[.01,.1,1,10,100]},cv=5,scoring='neg_root_mean_squared_error',n_jobs=-1); search.fit(Xtr,ytr)
model=search.best_estimator_; val=np.sqrt(mean_squared_error(yv,model.predict(Xv)))
model.fit(X,y); pred=model.predict(Xt); baseline=np.sqrt(mean_squared_error(yt,np.repeat(y.mean(),len(yt)))); rmse=np.sqrt(mean_squared_error(yt,pred))
joblib.dump(model,'models/eta_pipeline.joblib',compress=3)
open('reports/partB_eta_model.md','w').write(f'''# ETA model\nTarget: delivery_time_min; regression; RMSE minutes.\n\nBaseline test RMSE: {baseline:.4f}. Final Ridge RMSE: {rmse:.4f}; reduction: {(baseline-rmse)/baseline:.2%}. Validation RMSE: {val:.4f}.\n\nChosen parameters: `{search.best_params_}`. Test MAE: {mean_absolute_error(yt,pred):.4f}; R2: {r2_score(yt,pred):.4f}.\n\nLeakage register: order_id (identifier), cancelled (future outcome), refund_issued (post-outcome), delivery_time_min (target). prep_time_min and rider_load are retained as operational inputs in this exercise; production must confirm availability at quote time.\n''')
print(f'ETA: baseline RMSE={baseline:.3f}; final RMSE={rmse:.3f}; validation={val:.3f}')
