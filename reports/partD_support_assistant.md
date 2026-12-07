# Support assistant
Ticket sample size: 100; deterministic keyword triage accuracy: 0.9900.

Confusion matrix labels ['account', 'delivery_delay', 'food_quality', 'payment_failure', 'refund', 'wrong_item']:

[[13, 0, 0, 0, 0, 0], [0, 18, 0, 0, 0, 0], [0, 0, 15, 0, 0, 0], [0, 1, 0, 22, 0, 0], [0, 0, 0, 0, 13, 0], [0, 0, 0, 0, 0, 18]]

Retrieval uses local TF-IDF cosine similarity as the free dense-retrieval fallback. It does not use an LLM or Chroma in this environment. Golden set size: 16; supported answers: 13.

Policy answers quote the selected policy text; unsupported questions use the exact refusal string. Input prompt-injection checks and output PII/link sanitisation are applied.
