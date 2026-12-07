import pandas as pd,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error,precision_score,recall_score,f1_score
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
c=pd.read_csv('data/customers.csv'); cols=['monthly_orders','avg_order_value_inr','promo_share','late_night_share']; z=StandardScaler().fit_transform(c[cols])
rows=[]; models={}
for k in range(2,8):
 m=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z); models[k]=m; rows.append((k,m.inertia_,float('nan')))
# Dunn index is expensive O(n^2); compute exact pairwise distances for 1,800 customers.
from scipy.spatial.distance import cdist
D=cdist(z,z)
for j,(k,_,_) in enumerate(rows):
 lab=models[k].labels_; within=max(D[np.ix_(lab==g,lab==g)].max() for g in range(k)); between=min(D[np.ix_(lab==a,lab==b)].min() for a in range(k) for b in range(a+1,k)); rows[j]=(k,models[k].inertia_,between/within if within else 0)
k=3; m=models[k]; c['segment']=m.labels_; pca=PCA().fit(z); cent=PCA(n_components=2).fit(z).transform(m.cluster_centers_)
prof=c.groupby('segment')[cols].mean(); prof['size']=c.segment.value_counts().sort_index(); prof['action']=['Loyalty perks and convenience benefits','Value bundles and targeted promotions','Premium discovery and late-night offers']
orders=pd.read_csv('data/train.csv'); orders2=pd.read_csv('data/test.csv'); o=pd.concat([orders,orders2]); truth=set(pd.read_csv('data/anomaly_truth.csv').order_id)
features=['items','order_value_inr','distance_km','prep_time_min','rider_load']; vals=o.order_value_inr; zscore=(vals-vals.mean())/vals.std(); q1,q3=vals.quantile([.25,.75]); flags={'z-score':zscore.abs()>3,'IQR':(vals<q1-1.5*(q3-q1))|(vals>q3+1.5*(q3-q1))}
X=o[features].fillna(o[features].median()); iso=IsolationForest(contamination=.01,random_state=42).fit_predict(X)==-1; flags['Isolation Forest']=iso
metrics=[]
for n,f in flags.items():
 tp=sum(bool(v) and oid in truth for v,oid in zip(f,o.order_id)); fp=int(np.sum(f))-tp; fn=len(truth)-tp; pr=tp/(tp+fp) if tp+fp else 0; re=tp/(tp+fn); metrics.append((n,int(np.sum(f)),tp,pr,re,2*pr*re/(pr+re) if pr+re else 0))
inter=pd.read_csv('data/interactions.csv'); a,b=train_test_split(inter,test_size=.2,random_state=42); users=3000; items=80
mat=a.pivot_table(index='user_id',columns='restaurant_id',values='rating').reindex(index=range(1,users+1),columns=range(1,items+1)); means=mat.mean(axis=1); centered=mat.sub(means,axis=0).fillna(0); sim=cosine_similarity(centered.T)
def predict(u,i,mat,means,sim,global_mean):
 if u not in means or pd.isna(means[u]): return global_mean
 rated=mat.loc[u].dropna(); neigh=[(j,float(sim[i-1,j-1])) for j in rated.index if sim[i-1,j-1]>0 and j!=i]; neigh=sorted(neigh,key=lambda x:(-x[1],x[0]))[:10]
 if not neigh:return float(means[u])
 return float(means[u]+sum(s*(rated[j]-means[u]) for j,s in neigh)/sum(abs(s) for _,s in neigh))
global_mean=a.rating.mean(); gp=np.repeat(global_mean,len(b)); ip=[predict(r.user_id,r.restaurant_id,mat,means,sim,global_mean) for r in b.itertuples()]
rep=f'''# Customer intelligence\n## K-means selection\n\n{pd.DataFrame(rows,columns=['K','WCSS','Dunn']).to_markdown(index=False)}\n\nK=3 selected as an interpretable compromise; profiles below.\n\n{prof.to_markdown()}\n\nPCA explained variance: {pca.explained_variance_ratio_.round(5).tolist()}; components for 95%: {int(np.argmax(np.cumsum(pca.explained_variance_ratio_)>=.95)+1)}. Centroids (2D): `{cent.round(4).tolist()}`. PCA is linear and may miss nonlinear structure. It also compresses information, so separated original-space clusters may overlap in two dimensions.\n\n## Anomaly detection\n\n{pd.DataFrame(metrics,columns=['method','flagged','TP','precision','recall','F1']).to_markdown(index=False)}\n\n## Recommender\nSparsity: {1-len(inter)/(3000*80):.4f}. Global mean RMSE: {mean_squared_error(b.rating,gp)**.5:.4f}; item-based RMSE: {mean_squared_error(b.rating,ip)**.5:.4f}. User-based mean-centering, positive cosine neighbours, top 10.\n'''
open('reports/partC_customer_intelligence.md','w').write(rep)
print(f'Part C complete: interaction sparsity={1-len(inter)/(3000*80):.3f}; recommender RMSE={mean_squared_error(b.rating,ip)**.5:.3f}')
