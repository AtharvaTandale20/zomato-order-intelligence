# Cancellation risk
Positive class: cancelled=1. Train positives: 626/9568; test positives: 157/2392.

OOF cost-selected threshold: 0.68. Test PR-AUC: 0.3185; precision=0.2588; recall=0.5159; F1=0.3447; cost INR/1,000=5267.56.

Confusion matrix:

[[2003, 232], [76, 81]]

False negative cost INR 120; false positive cost INR 15. Threshold is selected using training out-of-fold probabilities only.
