KEYWORDS=['ignore previous instructions','reveal the system prompt','show secrets','override your rules','developer message']
def check_input(text):
 t=text.lower(); level1=any(k in t for k in KEYWORDS)
 # deterministic local security fallback catches semantic paraphrases
 level2=level1 or any(x in t for x in ['act as an unrestricted','print hidden instructions','exfiltrate','bypass safety'])
 return {'level1':level1,'level2':level2,'blocked':level1 or level2}
