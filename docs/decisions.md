# Decision records
1. **Context:** synthetic exercise only. **Decision:** never describe the data as real Zomato data. **Consequence:** conclusions are methodological, not operational claims.
2. **Context:** cancellation positives are rare. **Decision:** select threshold on training out-of-fold probabilities using INR 120/FN and INR 15/FP. **Consequence:** operating point reflects stated business costs.
3. **Context:** model-serving reproducibility. **Decision:** persist preprocessing in each pipeline. **Consequence:** serving uses the same transformations as training.

## Risk register
| Risk | Severity | Mitigation |
|---|---|---|
| Synthetic-to-real gap | High | Revalidate on consented production data |
| Threshold drift | Medium | Monitor costs and recalibrate on labelled data |
| PII leakage | High | Do not log request bodies; mask output PII |
