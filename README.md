# masnaa

**A model release platform: canary traffic, automatic rollback, drift monitoring, and a CI gate.**

A model that scores well offline can still lose money in production. masnaa is the small, complete
piece of infrastructure that stands between a trained model and the traffic it serves: a new version
goes out to a slice of requests, is compared against the version already in production on real
outcomes, and is either promoted once or rolled back automatically with a recorded reason.

Live demo: **https://mahmoudabdalhamid10-alt.github.io/masnaa/**

## What it does

| Piece | File | Behaviour |
| --- | --- | --- |
| Training | `src/model.py` | TF-IDF (1-2 grams) + logistic regression, two candidate configs, versioned artifacts |
| Canary router | `src/canary.py` | Deterministic traffic split, per-version stats, error / latency / quality gates, promote once, roll back once |
| Drift detection | `src/drift.py` | PSI, KS and OOV rate against a reference stream, with a fixed verdict rule |
| Serving | `src/api.py` | FastAPI: `/predict`, `/health`, `/metrics`, `/metrics/prometheus`, `/canary/promote`, `/canary/rollback`, `/drift` |
| Replay | `src/simulate.py` | Pushes every held-out message through the platform twice and writes `docs/report.json` |
| CI | `.github/workflows/ci.yml` | Tests, retrain, evaluation gate: AUC below 0.98 or a broken canary serving more than 200 requests fails the build |

## Results

Held-out split of the UCI SMS Spam Collection (5,572 parsed messages from the 5,574-line UCI file, stratified, no train/test overlap):

| Model | Config | AUC |
| --- | --- | --- |
| stable 1.0.0 | min_df 2, C=1.0 | 0.9919 |
| candidate 1.1.0 | min_df 1, C=4.0 | 0.9928 |
| corrupted candidate | same config, labels wrong 1 in 3 | 0.9221 |

Two replays, identical traffic:

| Scenario | Outcome | Numbers |
| --- | --- | --- |
| Healthy candidate | **promoted once**, weight 0.1 → 1.0 | canary accuracy 0.977 vs stable 0.961 |
| Corrupted candidate | **rolled back after 42 requests** | canary 0.929 vs stable 0.964, reason recorded |

Drift, scoring the stable model on a shifted stream: PSI 0.509, KS 0.304, OOV 15.1% → verdict `drift`.

The corrupted model is the interesting case. At 0.92 AUC it would pass a casual offline review. It is
caught only because the platform compares it to the model already serving, on labelled production
traffic. That comparison is the product.

## Run it

```bash
pip install -r requirements.txt
python -m src.simulate          # retrain, replay both scenarios, rewrite docs/report.json
python -m pytest -q             # 10 tests
uvicorn src.api:app --port 8000
```

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"text":"free prize, claim now"}'
# {"score":0.9914,"label":1,"version":"canary","latency_ms":1.525}
```

Docker:

```bash
docker compose up --build
```

## Design decisions

**Promotion is one-way and once.** Without a guard the quality gate fires on every request once the
canary is ahead, which floods the event log and makes the release look unstable. `maybe_rollback`
returns early at weight 1.0, so a release produces exactly one terminal event.

**Three gates, not one.** Errors and latency catch a broken service within seconds; the quality gate
needs labels and catches a model that is wrong while looking healthy. In the replay labels are
instant, which flatters the quality gate: in production it would act on a delay, so the error and
latency gates are what protect the first minutes.

**The router is the observability.** Every response is tagged with the version that served it, so
accuracy, error rate and p95 are attributable per version with no extra plumbing.

**Deterministic split.** The canary slice is chosen by request counter, not by random draw, so a
replay is reproducible and a test can assert exact behaviour.

## Limitations

- Labels in the replay arrive with the request. Real feedback is delayed; the code path supports that
  (labels are recorded separately from requests) but the replay does not model the delay.
- The drift stream is synthetic: vocabulary and class balance are shifted deliberately. The detector
  is real, the claim is not that any specific traffic source drifts this way.
- Docker was not available in the build environment. The image and compose file are written and
  reviewed, not built here.
- No Kubernetes, no feature store, no scheduler. This is the release-safety core on purpose; those
  layers would sit around it, not replace it.
- Single-process state. Metrics live in memory; a multi-replica deployment would move them to Redis
  or Prometheus.

## Data

UCI Machine Learning Repository, SMS Spam Collection (id 228), 5,574 messages, 13.4% spam.

## Layout

```
src/data.py       load, stratified split, shifted drift stream
src/model.py      train, save, load
src/canary.py     CanaryRouter: split, stats, gates, promote, rollback
src/drift.py      psi, ks, oov_rate, verdict
src/api.py        FastAPI serving layer
src/simulate.py   replay + report
tests/            canary, drift, model
docs/             dashboard (reads report.json)
```
