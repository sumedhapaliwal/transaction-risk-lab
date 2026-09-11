# Model card

## Intended use

Research and demonstration of transaction-monitoring methods on synthetic data: ranking transfers
for review, and comparing what different inputs and model families add.

**Not suitable for** decisions about real people, accounts or payments, for regulatory
monitoring, or for estimating performance on real data. Nothing here has been validated outside the
project's generator.

## Models

| Name | Kind | Inputs | Trained choices |
| --- | --- | --- | --- |
| `rules` | six fixed rules | causal history features | none (calibration only) |
| `tabular` | gradient-boosted trees | transfer attributes and each account's own history | one predeclared setting in the demo |
| `graph` | the same trees | tabular inputs plus relationship features | the same |
| `gnn` (optional) | directed message passing | raw attributes and a past-only neighbourhood | epoch |
| `temporal` (optional) | memory and neighbour attention, after TGN | raw attributes, account memory, neighbours | epoch |

Details: [method.md](method.md).

## Training data and labels

Synthetic events from the project's generator ([dataset card](dataset-card.md)). Fitting uses only
labels available by the end of the train window; selection, calibration and thresholds only those
available when the test period starts.

## Performance

Measured values with intervals, splits and versions are in
[reports/demo](../reports/demo/report.md) and
[reports/demo-neural](../reports/demo-neural/report.md); delayed-label and seed-to-seed results in
[reports/experiments](../reports/experiments/report.md); where the models fail in
[reports/demo/failures.md](../reports/demo/failures.md).

## Known limitations

- The models learn this generator's patterns, including choices made by its author.
- Early transfers in a suspicious sequence are detected much less often than later ones.
- Legitimate gather, scatter and loop behaviour among friends and families causes false alerts.
- Very few events involve accounts without history, so performance on new accounts is unknown.
- Calibrated probabilities refer to this data's base rate and would not transfer.
- Scores and relationship observations are not explanations and not evidence of wrongdoing.

## Fairness and privacy

Accounts are generated identifiers with no personal attributes, so no statement about effects on
groups of people can be made from this work. Real transaction data would need a separate assessment,
legal basis and access control, none of which this project provides.
