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

## IBM AML import

The project does not download or redistribute IBM's data. IBM's AML transactions are themselves
synthetic. IBM describes the data as released under CDLA-Sharing-1.0, separately from the licence
of its repository ([references](references.md)). Obtain a `*_Trans.csv` file under those terms and
import it with `transaction-risk import-ibm --source <file>`. Files under `data/raw/` and
`artifacts/` are ignored by Git.

**Status: not yet run on IBM data.** The expected header and timestamp format follow IBM's public
preprocessing script; the currency and payment-format names the importer recognises have not been
checked against the files. Unrecognised values are rejected with a reason, so check
`import_report.json` after the first import.

| Source column | Becomes |
| --- | --- |
| Timestamp (`YYYY/MM/DD HH:MM`, read as UTC) | `timestamp` |
| From Bank + first Account | `source_account` as `bank:account`, text, leading zeros kept |
| To Bank + second Account | `destination_account` |
| Amount Paid, Payment Currency | `amount_minor`, `currency` (8 decimals for Bitcoin, else 2) |
| Payment Format | `payment_type` |
| Is Laundering | `is_suspicious` |

Amount Received and Receiving Currency are not used.

- **Window.** The first `max_events` events from `start` form one contiguous window, including
  every event that shares its last timestamp. Prevalence in the window and in the whole file are
  both reported, with per-day counts.
- **Identifiers.** The file has none, so `transaction_id` is the data row number.
- **Rejected rows** are counted by reason; up to 10,000 are listed in `rejected.csv`.
- **Identical rows** may be separate transfers. They are kept and counted unless
  `drop_identical = true`.
- **Label timing** is an assumption: each label becomes available a random, seeded number of hours
  after its event (`label_delay_min_hours` to `label_delay_max_hours`).
- **No pattern truth** is imported, so there are no per-pattern slices.

The window may cover only a short time. Check `span_hours` in the report: top-K periods, label
delay and split shares must make sense for it, and intervals need at least five test periods.
