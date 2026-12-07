import pandas as pd,numpy as np
from scipy.stats import ks_2samp
NUM=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']
def psi(ref,cur):
 q=np.unique(np.quantile(ref.dropna(),np.linspace(0,1,11))); q[0]=-np.inf; q[-1]=np.inf
 if len(q)<2:return 0.,0
 a=np.histogram(ref.dropna(),q)[0].astype(float); b=np.histogram(cur.dropna(),q)[0].astype(float); a=a/a.sum(); b=b/b.sum(); a=np.where(a==0,1e-4,a); b=np.where(b==0,1e-4,b)
 return float(np.sum((b-a)*np.log(b/a))),len(q)-1
def compare(ref,cur):
 out=[]
 for c in NUM:
  p,n=psi(ref[c],cur[c]); ks=ks_2samp(ref[c].dropna(),cur[c].dropna()).pvalue; out.append((c,n,p,ks,'significant drift' if p>.2 else 'monitor' if p>=.1 else 'no drift'))
 return pd.DataFrame(out,columns=['feature','bins','PSI','KS_p','status'])
if __name__=='__main__':
 a=pd.read_csv('data/train.csv'); b=pd.read_csv('data/test.csv'); print('Unshifted\n',compare(a,b).to_string(index=False)); s=b.copy(); s.distance_km=s.distance_km+4; print('Shifted\n',compare(a,s).to_string(index=False))
