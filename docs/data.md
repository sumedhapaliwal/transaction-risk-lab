# Data

## Records

| Table | Fields | Notes |
| --- | --- | --- |
| `transactions.csv` | transaction_id, source_account, destination_account, timestamp, amount_minor, currency, payment_type, dataset_id | What a monitoring system would observe. Integer minor units, one currency, UTC. |
| `outcomes.csv` | transaction_id, is_suspicious, label_available_at | Labels, kept apart from model inputs. |
| `truth.csv` | transaction_id, pattern, episode_id | Generator truth. Read only by the evaluator. |

Validation drops exact duplicate records, rejects two different records with one ID, and rejects
empty values, non-integer or non-positive amounts, unknown payment types and mixed currencies.

## Synthetic generator

`src/transaction_risk/data/generator.py`, identifier `synthetic-v1-seed<seed>`. The same
configuration and dependency versions give identical tables.

Routine activity: payroll, recurring bills, household transfers, card shopping, peer payments and
weekly merchant settlement.

Legitimate look-alikes: group collections forwarded to a venue (gather then forward), one payer
funding several relatives (scatter), and friends settling debts around a circle (cycle).

Injected suspicious sequences, spread evenly through the period: gather-scatter, scatter-gather,
cycle and layering chain. Participants are drawn from the same population as everyone else. Account
identifiers are assigned randomly. Suspicious amounts are drawn from log-normal distributions that
overlap routine amounts, although their typical values are higher than those of everyday
payments, and they include more wire transfers than routine peer payments do. No rule of the form
"amount above X" defines a label. Follow-on transfers in both legitimate and suspicious sequences
draw their time of day from the same daytime-weighted distribution as other activity.

Each label becomes available 1 to 7 days (uniform, configurable) after its event, whether it is
positive or negative.

## What this data cannot show

The generator was written for this project. Its patterns, base rates and label delays are
assumptions, not measurements. A model that scores well here has learned this generator. Nothing
here indicates performance on real payments, card fraud, credit risk or money laundering in
practice.

## External data

No external dataset is downloaded or imported by the current release. The IBM AML synthetic data
(see [references](references.md)) is distributed under CDLA-Sharing-1.0, separately from the
licence of the repository that describes it.
