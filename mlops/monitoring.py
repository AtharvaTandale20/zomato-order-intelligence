from collections import deque
import numpy as np
class Metrics:
 def __init__(self): self.total_predictions=0; self.total_errors=0; self.flags=deque(maxlen=100); self.latencies=deque(maxlen=1000)
 def record(self,latency,flag=None,error=False):
  self.total_predictions+=1; self.total_errors+=int(error); self.latencies.append(float(latency))
  if flag is not None:self.flags.append(int(flag))
 def summary(self):
  a=np.array(self.latencies or [0]); return {'total_predictions':self.total_predictions,'total_errors':self.total_errors,'flag_share_last_100':float(np.mean(self.flags)) if self.flags else 0,'p50_ms':float(np.percentile(a,50)),'p95_ms':float(np.percentile(a,95)),'p99_ms':float(np.percentile(a,99))}
metrics=Metrics()
