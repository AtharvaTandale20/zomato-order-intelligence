from mlops.pipeline_gates import run_gates
from mlops.monitoring import metrics
from mlops.drift import compare
import pandas as pd
print('Gate status:',run_gates())
a=pd.read_csv('data/train.csv'); b=pd.read_csv('data/test.csv'); print('Drift comparison\n',compare(a,b).to_markdown(index=False))
