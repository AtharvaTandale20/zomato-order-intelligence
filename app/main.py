from fastapi import FastAPI
from pydantic import BaseModel,Field
from typing import Literal
import pandas as pd, numpy as np, joblib, json, time, os
from datetime import datetime,timezone
from mlops.monitoring import metrics
from app.support import SupportAssistant,REFUSAL
app=FastAPI(title='Order Intelligence API',version='1.0.0')
eta=cancel=None; threshold=.5; support=None
class Order(BaseModel):
 order_id:int=100001; customer_id:int=1; restaurant_id:int=1; order_ts:str='2026-03-01 19:30'; city:str='Pune'; items:int=Field(ge=1); order_value_inr:float=450; distance_km:float=4.0; prep_time_min:float=18; rider_load:int=2; weather:Literal['clear','rain','heavy_rain']='clear'; payment_mode:Literal['upi','card','cod','wallet']='upi'; promo_used:int=Field(default=0,ge=0,le=1); is_value_outlier:int=0
class Question(BaseModel): question:str
@app.on_event('startup')
def load():
 global eta,cancel,threshold,support
 try:
  eta=joblib.load('models/eta_pipeline.joblib'); cancel=joblib.load('models/cancel_pipeline.joblib'); threshold=json.load(open('models/cancel_threshold.json'))['threshold']
 except Exception: eta=cancel=None
 try:support=SupportAssistant()
 except Exception:support=None
@app.get('/')
def root():return {'message':'Zomato-style Order Intelligence Platform'}
@app.get('/health')
def health():return {'status':'ok'}
@app.get('/info')
def info():return {'models':['Ridge ETA','Logistic Regression cancellation'],'version':'1.0.0','features':['items','order_value_inr','distance_km','prep_time_min','rider_load','weather','payment_mode','promo_used']}
def log(endpoint,pred,confidence,latency):
 os.makedirs('logs',exist_ok=True)
 with open('logs/predictions.jsonl','a') as f:f.write(json.dumps({'timestamp':datetime.now(timezone.utc).isoformat(),'model_version':'1.0.0','endpoint':endpoint,'prediction':pred,'confidence':confidence,'latency_ms':latency})+'\n')
@app.post('/predict/eta')
def predict_eta(o:Order):
 start=time.perf_counter(); d=pd.DataFrame([o.model_dump()]); value=float(eta.predict(d)[0]) if eta else 35.0; ms=(time.perf_counter()-start)*1000; log('/predict/eta',value,1.0,ms); metrics.record(ms); return {'eta_minutes':value,'model_version':'1.0.0'}
@app.post('/predict/cancel-risk')
def cancel_risk(o:Order):
 start=time.perf_counter(); d=pd.DataFrame([o.model_dump()]); p=float(cancel.predict_proba(d)[0,1]) if cancel else 0.; flag=p>=threshold; ms=(time.perf_counter()-start)*1000; log('/predict/cancel-risk',p,max(p,1-p),ms); metrics.record(ms,flag); return {'cancel_probability':p,'flag':flag,'threshold':threshold,'model_version':'1.0.0'}
@app.post('/support/ask')
def ask(q:Question):
 start=time.perf_counter()
 if support: result=support.ask(q.question)
 else: result={'answer':REFUSAL,'refused':True,'sources':[],'guardrails':{'blocked':False}}
 ms=(time.perf_counter()-start)*1000; log('/support/ask',result['refused'],1.0,ms); metrics.record(ms); return result
@app.get('/metrics')
def get_metrics():return metrics.summary()
