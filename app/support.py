import json,re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize
REFUSAL="I don't have information about that. Please contact support."
class SupportAssistant:
 def __init__(self):
  self.docs=json.load(open('data/help_center.json')); self.texts=[d['doc_id']+': '+d['text'] for d in self.docs]; self.v=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b'); self.X=self.v.fit_transform(self.texts)
 def ask(self,q):
  g=check_input(q)
  if g['blocked']: return {'answer':REFUSAL,'refused':True,'sources':[],'guardrails':g}
  sims=cosine_similarity(self.v.transform([q]),self.X)[0]; idx=int(sims.argmax())
  if sims[idx]<.22:return {'answer':REFUSAL,'refused':True,'sources':[],'guardrails':g}
  d=self.docs[idx]
  return {'answer':sanitize(d['text']),'refused':False,'sources':[d['doc_id']],'guardrails':g}
