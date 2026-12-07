import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib,os
os.makedirs('models',exist_ok=True)
d=json.load(open('data/help_center.json')); docs=[x['doc_id']+': '+x['text'] for x in d]
v=TfidfVectorizer(token_pattern=r'(?u)\b\w+\b'); X=v.fit_transform(docs); joblib.dump((v,X,docs),'models/support_tfidf.joblib')
print(f'Built local TF-IDF retrieval index: {X.shape[0]} documents, {X.shape[1]} terms')
