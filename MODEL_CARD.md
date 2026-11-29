# Model card — masnaa reference model

## Model
TF-IDF (word 1-2 grams, sublinear tf, min_df 2) + logistic regression (C=1.0, max_iter 400).
Binary classifier: SMS spam vs legitimate.

## Intended use
Reference model for the release platform. It exists so the canary, rollback and drift machinery has
something real to deploy. Not intended for production filtering decisions without retraining on the
target traffic.

## Data
UCI SMS Spam Collection, 5,574 English SMS messages, 13.4% spam, stratified 80/20 split.
The dataset is old (mostly 2011-era messages) and English only.

## Metrics (held-out)
- AUC 0.9919, accuracy 0.9608 at threshold 0.5, p95 inference latency 0.45 ms single process.

## Failure modes
- Short messages with one ambiguous token are scored on thin evidence.
- Non-English text is largely out of vocabulary; OOV rate on the shifted stream was 15.1%.
- The corrupted variant (labels wrong 1 in 3) still reaches 0.922 AUC, which is why offline metrics
  alone are not a release gate.

## Ethical notes
Spam classification touches real messages. Any deployment should keep a human appeal path, log the
version that produced each decision (this platform does), and avoid training on user content without
consent.

## Drift and monitoring
PSI and KS on predicted scores against a reference window, plus OOV rate on input tokens.
Thresholds: PSI > 0.25 or KS > 0.2 is drift, > 0.1 is watch.
