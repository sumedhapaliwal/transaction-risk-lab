# Comparison report

**Question.** How much do historical graph features and temporal graph models improve
suspicious-transaction detection compared with strong tabular baselines, under limited review
capacity and delayed labels?

**Short answer, for this project's synthetic data only.** Relationship features added to the same
boosted trees helped consistently: about 0.05 to 0.10 average precision in every seed, label delay
and update schedule tried. The two neural models, each with a single small setting, did clearly
worse than the trees. Nothing here shows how any of this would behave on real payments or on IBM's
data, which has not been run.

## Setup

- Data: [dataset card](dataset-card.md). 90 simulated days, about 23,000 transfers, 2.4% suspicious.
- Splits, label availability, models and metrics: [method.md](method.md).
- Numbers below come from [reports/demo](../reports/demo/report.md) (seed 7, label delay 1 to 7
  days), [reports/demo-neural](../reports/demo-neural/report.md) (the same data with both neural
  models) and [reports/experiments](../reports/experiments/report.md) (seeds 7, 11, 13 with fixed
  delays).

## Seed 7, held-out period

| Model | Average precision | 95% interval (day bootstrap) | Recall, top 10 per day |
| --- | ---: | --- | ---: |
| Fixed rules | 0.148 | 0.097 to 0.215 | 0.394 |
| Tabular trees | 0.551 | 0.443 to 0.654 | 0.670 |
| Trees with graph features | 0.623 | 0.500 to 0.737 | 0.691 |
| Graph neural network | 0.416 | 0.320 to 0.507 | 0.543 |
| Temporal memory model | 0.339 | 0.246 to 0.445 | 0.543 |

Graph features over tabular: +0.073 (95% interval +0.027 to +0.106). At a budget of ten reviews a
day the difference in recall is small (0.691 against 0.670): much of the gain is further down the
ranking.

## Label delay and update schedule

Mean average precision over three seeds.

| Delay (days) | Tabular, train window | Tabular, refit every 3 days | Graph, train window | Graph, refit every 3 days |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.593 | 0.636 | 0.672 | 0.699 |
| 1 | 0.591 | 0.625 | 0.667 | 0.688 |
| 3 | 0.586 | 0.612 | 0.659 | 0.684 |
| 7 | 0.586 | 0.613 | 0.668 | 0.683 |

- Delays of up to 7 days changed the train-window results little. The train window is long
  relative to the delay, so only its last days lose their labels.
- Using every label available when the test period starts (which adds the calibration and
  threshold days) helped more than refitting during the test period: fitting once at test start gave
  0.611 to 0.615 for tabular and 0.688 to 0.691 for graph.
- Refitting every 3 days was ahead of fitting once mainly when labels arrived immediately.
- Seeds differ by about as much as models do (for example tabular, train window, 3 days: 0.547 to
  0.647). Single-seed figures should be read with that in mind.

## Ablations

| Removed | Effect |
| --- | --- |
| Graph features (from the trees) | lower in every seed, delay and schedule |
| Memory (from the temporal model, 3-day delay) | mean 0.361 without, 0.336 with: no benefit shown |
| Time encoding (from the temporal model) | mean 0.330 without, 0.336 with: no clear effect |

The temporal results often peak at the last permitted epoch, so that model is probably
undertrained. These ablations say little about memory or time encoding in a well-trained model.

## Seen and new accounts

Over three seeds only 27 suspicious events involve an account that was inactive before the train
window ended. The graph-feature trees score them higher (about 0.77 to 0.83 average precision)
than the tabular trees (about 0.46 to 0.55), but the sample is too small to rely on.

## Where the models fail

From [failures.md](../reports/demo/failures.md), at the review-capacity threshold:

- The first two transfers of a suspicious sequence are caught far less often (recall 0.55 to 0.58
  for the trees) than the fifth and later ones (0.91 to 0.94). There is little history to use at
  that point.
- False alerts concentrate on legitimate behaviour with the same shape: family splits, settling up
  in a circle, peer payments and group collections. Payroll, bills, shopping and merchant settlement
  raise none for the trees.

## Operations

- Latency per event for features and one model call is a few milliseconds on the measured machine;
  see each report. Under concurrent load the service tops out at about 50 to 55 scored events per
  second in one process ([load test](../reports/load-test.md)).
- [Drift report](../reports/demo/monitoring.md): no input moved past the usual "moderate" level,
  as expected from a stationary generator. It says nothing about accuracy.

## Limits of these conclusions

One synthetic generator written for this project; three seeds; one estimator family for the
trees; one setting for each neural model; no real or external data; a time-of-day leak was found
and fixed after held-out results had been seen ([method.md](method.md)). Cost or money-saved
estimates are deliberately not given.
