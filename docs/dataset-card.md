# Dataset card: `synthetic-v1`

| | |
| --- | --- |
| Source | `src/transaction_risk/data/generator.py`, part of this project |
| Regenerate | `uv run transaction-risk generate` (settings in `configs/demo.toml`) |
| Default size | about 23,000 transfers, about 1,000 accounts, 90 simulated days |
| Label | `is_suspicious`: the transfer belongs to an injected sequence |
| Label timing | simulated, 1 to 7 days after the event (fixed delays in the experiments) |
| Currency | one (USD) |
| Personal data | none; all identifiers are random |

Contents, construction and record layout: [data.md](data.md).

## What it is for

Exercising a causal pipeline end to end and comparing methods under identical conditions.

## What it is not

It is not a sample of any bank's or payment service's traffic. Base rates, amounts, timing and the
suspicious patterns are assumptions. Results on it say nothing about real payment fraud, stolen
cards, credit risk or money laundering.

## Known artefacts

- Suspicious amounts and the share of wire transfers are higher than for routine peer payments.
- Suspicious sequences are complete within days and involve ordinary accounts chosen at random.
- There is no seasonality, merchant category, device, location or customer information.
- No new suspicious sequence starts in the last five days, so the end of the held-out period has
  fewer positives than the rest.
- A time-of-day artefact was found and removed; see
  [method.md](method.md#change-made-after-seeing-held-out-results).
