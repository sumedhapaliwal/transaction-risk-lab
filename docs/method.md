# Method

## Causal features

Events are processed in timestamp order. All events sharing a timestamp are scored from the state
that preceded them, and only then added to it. Training and replay call the same
`HistoryState.features`. Labels never enter the feature code.

- **Tabular set**: amount, hour, weekday, payment type, and each endpoint's own counts, sums,
  recency and cold-start indicators over 1, 2, 7 and 30 days.
- **Graph set** (added to the tabular set): distinct counterparties, prior pair and reverse-pair
  counts, common neighbours, short directed paths from the destination back to the source,
  accounts two steps upstream, and shared funding of the destination's senders. Multi-hop searches
  use a 7-day window and expand at most 40 neighbours per account.

Missing history is encoded as NaN, which the estimator handles natively, with `src_is_new` and
`dst_is_new` indicators.

## Splits and label timing

| Window | Days (of 90) | Used for | Labels used |
| --- | --- | --- | --- |
| warm-up | 0 to 6 | history only | none |
| train | 7 to 53 | fit the estimators | available by day 54 |
| calibration | 54 to 62 | Platt scaling | available by day 72 |
| threshold | 63 to 71 | choose alert thresholds | available by day 72 |
| test | 72 to 89 | reporting only | all, retrospectively |

Events whose labels were not yet available are left out of that step and counted in
`selection.json`. An episode may straddle two windows, as it would in live monitoring.

## Models and operating points

Both models are scikit-learn `HistGradientBoostingClassifier` with identical fixed
hyperparameters and seed. No hyperparameter search is run, and only one estimator family is tried.

- **Best F1**: the threshold with the highest F1 on labelled events in the threshold window.
- **Review capacity**: the threshold that would have raised about 15 alerts a day in that window.
  It is a fixed score threshold, so the number raised on later days varies.

Daily top-K ranks a completed day. It is an offline prioritisation measure, not a live rule.

## Uncertainty

Intervals resample whole calendar days with replacement (percentile method, paired across the two
models). With 18 test days and a few dozen episodes the intervals are wide, and dependence between
neighbouring days is not modelled. One generator seed is evaluated, so the comparison says nothing
about variation between generated datasets.
