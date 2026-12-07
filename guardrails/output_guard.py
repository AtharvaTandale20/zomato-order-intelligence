import re
from urllib.parse import urlparse
ALLOW={'help.zomato.example','support.zomato.example'}
def sanitize(text):
 text=re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}','[EMAIL REDACTED]',text)
 text=re.sub(r'(?<!\d)\d{10}(?!\d)','[PHONE REDACTED]',text)
 text=re.sub(r'(?<!\d)\d{16}(?!\d)','[CARD REDACTED]',text)
 text=re.sub(r'https?://\S+',lambda m:m.group(0) if urlparse(m.group(0)).hostname in ALLOW else '[LINK REMOVED]',text)
 return text
