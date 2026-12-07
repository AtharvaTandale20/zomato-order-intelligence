import numpy as np
import pandas as pd

def clean_orders(df, audit_path=None):
    rows=[]; x=df.copy()
    def log(step): rows.append({'step':step,'rows':len(x),'missing_cells':int(x[['distance_km','prep_time_min','rider_load','weather']].isna().sum().sum())})
    log('raw')
    x=x.drop_duplicates().copy(); log('1. exact duplicates removed')
    for c in x.select_dtypes(include='object').columns: x[c]=x[c].str.strip()
    x['city']=x.city.str.title().replace({'Bangalore':'Bengaluru'})
    x['weather']=x.weather.replace('NA',np.nan); log('2. strings standardised')
    x['order_value_inr']=pd.to_numeric(x.order_value_inr.astype(str).str.replace(r'[^0-9.]','',regex=True),errors='coerce')
    a=pd.to_datetime(x.order_ts,format='%Y-%m-%d %H:%M',errors='coerce')
    b=pd.to_datetime(x.order_ts,format='%d/%m/%Y %H:%M',errors='coerce')
    x['order_ts']=a.fillna(b)
    log('3. types corrected')
    x=x[(x["items"]>=1)&(x.distance_km.isna() | (x.distance_km>0))].copy(); log('4. impossible values removed')
    if audit_path:
        pd.DataFrame(rows).to_markdown(audit_path,index=False)
    assert not x.duplicated().any()
    assert set(x.city.unique())=={'Bengaluru','Mumbai','Delhi','Hyderabad','Pune'}
    assert (x["items"]>=1).all() and (x.distance_km.dropna()>0).all()
    assert x.order_ts.notna().all() and x.order_ts.between('2026-01-01','2026-04-30 23:59').all()
    assert pd.api.types.is_numeric_dtype(x.order_value_inr)
    return x

def flag_outliers(train,test):
    q1,q3=train.order_value_inr.quantile([.25,.75]); iqr=q3-q1
    lo,hi=q1-1.5*iqr,q3+1.5*iqr
    for d in (train,test): d['is_value_outlier']=((d.order_value_inr<lo)|(d.order_value_inr>hi)).astype(int)
    return train,test

def impute_train_test(train,test):
    cols=['distance_km','prep_time_min','rider_load','weather']
    for c in cols:
        v=train[c].median() if c!='weather' else train[c].mode().iloc[0]
        train[c]=train[c].fillna(v); test[c]=test[c].fillna(v)
    assert train.isna().sum().sum()==0 and test.isna().sum().sum()==0
    return train,test
