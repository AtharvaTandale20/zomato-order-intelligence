import pandas as pd,json
from app.support import SupportAssistant
from sklearn.metrics import accuracy_score,confusion_matrix
T=pd.read_csv('data/tickets.csv'); cats=sorted(T.category.unique()); sample=T.sample(100,random_state=42)
def classify(t):
 s=t.lower()
 if any(x in s for x in ['refund','money back','reimbursement']):return 'refund'
 if any(x in s for x in ['wrong','missing','different dish','someone else']):return 'wrong_item'
 if any(x in s for x in ['payment','upi','debited','charged','wallet balance','card declined']):return 'payment_failure'
 if any(x in s for x in ['cold','stale','hair','soggy','oily','quality','biryani tasted']):return 'food_quality'
 if any(x in s for x in ['log in','account','phone number','otp','address','delete my account']):return 'account'
 return 'delivery_delay'
pred=[classify(x) for x in sample.text]; assistant=SupportAssistant(); golden=json.load(open('data/golden_set.json')); results=[assistant.ask(x['question']) for x in golden]
open('reports/partD_support_assistant.md','w').write(f'''# Support assistant\nTicket sample size: {len(sample)}; deterministic keyword triage accuracy: {accuracy_score(sample.category,pred):.4f}.\n\nConfusion matrix labels {cats}:\n\n{confusion_matrix(sample.category,pred,labels=cats).tolist()}\n\nRetrieval uses local TF-IDF cosine similarity as the free dense-retrieval fallback. It does not use an LLM or Chroma in this environment. Golden set size: {len(golden)}; supported answers: {sum(not r['refused'] for r in results)}.\n\nPolicy answers quote the selected policy text; unsupported questions use the exact refusal string. Input prompt-injection checks and output PII/link sanitisation are applied.\n''')
print(f'Part D complete: triage accuracy={accuracy_score(sample.category,pred):.3f}; golden questions={len(golden)}')
