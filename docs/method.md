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

Amounts in different currencies are never added: monetary sums, means and ratios use only history
in the current event's currency, while counts and relationship features use all of it. A
currency code is a model input only when the training data holds more than one currency. Each
account keeps at most 1,000 transfers per direction within 30 days (`history_max_events`), so
counts for very busy accounts saturate. The demo data does not reach that limit.

## Splits and label timing

For the demo run (imported data uses shares of the events in time order instead):

| Window | Days (of 90) | Used for | Labels used |
| --- | --- | --- | --- |
| warm-up | 0 to 6 | history only | none |
| train | 7 to 53 | fit the estimators | available by day 54 |
| calibration | 54 to 62 | model selection, Platt scaling | available by day 72 |
| threshold | 63 to 71 | choose alert thresholds | available by day 72 |
| test | 72 to 89 | reporting only | all, retrospectively |

The resolved timestamps are saved in `splits.json`. Events whose labels were not yet available are
left out of that step and counted in `selection.json`. An episode may straddle two windows, as it would in live monitoring.

## Models and operating points

Both boosted models are scikit-learn `HistGradientBoostingClassifier` with the same seed and the
same predeclared list of hyperparameter candidates (in `models/baselines.py`). A run tries the
first `models.candidates` of them and keeps the one with the highest average precision on the
calibration window. The demo tries one; `configs/ibm.toml` tries three. Calibration then uses the
same window, so calibration-window figures are optimistic; test data plays no part.

The rule baseline (`models/rules.py`) scores the share of six fixed rules that fire: pass-through
of recent inflow, fan-in to either party, a short path back to the source, an unusual amount, and a
large first payment to a new counterparty. Nothing in it is fitted or tuned apart from the same
probability calibration, which does not change its ranking. The rules were written by someone who
knows the generator.

- **Best F1**: the threshold with the highest F1 on labelled events in the threshold window.
- **Review capacity**: the threshold that would have raised about 15 alerts a day in that window.
  It is a fixed score threshold, so the number raised on later days varies.

Top-K ranks a completed period (a day by default). It is an offline prioritisation measure, not a
live rule.

## Uncertainty

Intervals resample whole periods (days by default) with replacement (percentile method, paired
across models). No interval is reported from fewer than five periods. With 18 test days and a few dozen episodes the intervals are wide, and dependence between
neighbouring days is not modelled. One generator seed is evaluated, so the comparison says nothing
about variation between generated datasets.

## Directed graph neural network

`models/gnn.py`, an optional extra. It adapts some ideas from IBM's Multi-GNN and is not a
reproduction of it or of its protocol.

- **Context.** For each transfer, up to 16 earlier transfers per direction for each of its two
  accounts within 7 days, then up to 4 per direction for up to 32 of their counterparties
  (`models/temporal_context.py`). Only events with a strictly earlier timestamp are eligible; the
  target itself is not in the graph. Repeated transfers are separate edges.
- **Inputs.** Edges carry amount, age, payment type and currency. Nodes carry markers for the two
  target accounts and their degree within the sample. The classifier also sees the target's own
  amount, hour, weekday, payment type and currency. No account identifiers, no engineered history
  features and no labels of context events are used.
- **Network.** Two layers of `GINEConv`, with separate weights along and against edge direction.
  Reverse messages use the same past-only edges, so they add no later information.
- **Training.** One fixed setting (hidden size 32, batch 256, positive-class weight 5, at most 15
  epochs). Fitted on the training rows whose labels were available; the epoch is chosen by average
  precision on the calibration window, then Platt-calibrated on it. Operating points use the same
  rules as the other models.
- **Reload.** The checkpoint is loaded with `weights_only=True`. Tests check that a reloaded model
  reproduces the saved scores and that removing later events does not change earlier scores.

## Temporal memory model

`models/temporal.py`, part of the same optional extra. TGN (Rossi et al.) is the reference; this is
an adaptation with its own protocol.

- **Order.** Time is cut into one-hour buckets. All events in a bucket are scored from the memory
  and neighbour lists as they stood before the bucket, then the bucket is added. The paper instead
  processes fixed-size batches. Scores may be up to an hour stale.
- **Memory** is one vector per account, updated by a GRU from the averaged messages of a bucket. A
  run starts from empty memory. A checkpoint can be resumed on the same history, also with later
  events added; it is refused if the processed history differs.
- **Embedding** is one attention layer over an account's ten most recent neighbours, with the time
  elapsed encoded by learned cosines.
- **Labels** enter only the training loss. Replaying calibration and test history updates memory
  without them.
- **Training.** One fixed setting, at most 8 epochs, epoch chosen on the calibration window. The
  best epoch is often at or next to the limit (7 of 8 in the demo run), so it may be undertrained;
  the limit was not raised after held-out results had been read.

## Delayed labels and ablations

`configs/experiments.toml` fixed the matrix before it was run: generator seeds 7, 11 and 13; every
label arriving exactly 0, 1, 3 or 7 days after its event; boosted trees under three schedules
(train window only, fitted once at test start, refitted every 3 days); the temporal model with the
train window, and without memory or without time encoding at a 3-day delay. Graph features are
ablated by comparing `tabular` with `graph`. `evaluation/delayed.py` holds the rules for which
labels each fit may use. Results: [reports/experiments](../reports/experiments/report.md).

The comparison is not perfectly even: the temporal model picks its epoch using calibration labels,
which the `train_window` trees do not use at all. This favours the temporal model, which still
scores lower.

## Change made after seeing held-out results

The first version of the generator offset follow-on transfers in suspicious sequences by a random
number of hours, so a disproportionate share of them fell at night (19.6% of suspicious events in
hours 00 to 05 UTC, against 3.7% of the rest). `hour` is a model feature, so both models could
use this. A code review found it after held-out results had been computed and read.

The generator now gives follow-on transfers, legitimate and suspicious alike, the same
daytime-weighted time of day (3.1% night events in both classes).

| Held-out average precision | Before | After |
| --- | ---: | ---: |
| Tabular | 0.527 | 0.551 |
| Tabular + graph | 0.610 | 0.623 |

Splits, feature definitions and model hyperparameters did not change. The fix changes the
generated events, including those in the test period, so the two columns are not measured on
identical data. Because the test period had been looked at before the change, the current figures
are not from a completely untouched test set.

