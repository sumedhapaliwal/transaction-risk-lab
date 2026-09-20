# HTTP service

A local service over a prepared run. It uses the same feature, replay and evidence code as the
application.

```
uv run transaction-risk demo --no-serve        # prepare a run once
uv run transaction-risk serve                  # http://127.0.0.1:8001
```

Interactive schema: `http://127.0.0.1:8001/docs`. Use `--run-dir` for another run.

**There is no authentication, rate limit or TLS.** Keep it on the loopback interface, and run one
process per run directory.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /health` | status and event count |
| `GET /run` | dataset, splits, model versions and alert thresholds |
| `GET /transactions?start=&end=` | events in a time range with saved scores (`model`, `limit` up to 500, `offset`) |
| `GET /session` | scoring session: start, clock, history and submitted counts |
| `POST /score` | score up to 100 new events |
| `POST /replay/reset` | start a new session at a time (`{"as_of": "..."}`) |
| `GET /alerts` | alert queue (`model`, `policy` = `capacity` or `f1`, `as_of`, `limit`, `offset`) |
| `GET /alerts/{transaction_id}` | evidence and analyst annotations |
| `GET /alerts/{transaction_id}/evidence` | the evidence as a JSON download |
| `POST /alerts/{transaction_id}/annotations` | add a note on a held-out alert: `state` is `reviewing`, `escalated` or `dismissed` |
| `GET /accounts/{account}/history` | an account's transfers up to a time |

`model` accepts a name (`rules`, `tabular`, `graph`) or the exact saved version from `GET /run`.
Saved predictions of the optional neural models can be queried, but `POST /score` uses only the
three models that score from the shared features.

## Scoring a new event

```
curl -s -X POST http://127.0.0.1:8001/score -H "Content-Type: application/json" -d '{
  "events": [{
    "transaction_id": "NEW-1",
    "source_account": "AC000861",
    "destination_account": "AC002572",
    "timestamp": "2025-04-01T12:00:00Z",
    "amount_minor": 12500,
    "currency": "USD",
    "payment_type": "instant"
  }]
}'
```

Amounts are integers in minor units (cents; hundred-millionths for Bitcoin).

## Semantics

- A session starts after the last event of the run. To replay earlier events, reset it first.
- Events must not be older than the session clock (`409`).
- Events with the same timestamp never see each other, whether they arrive together or in separate
  requests.
- Resending an identical event returns the first result with `duplicate: true` and counts it once.
  Reusing an ID with other content, or an ID already in the history, is refused (`409`).
- A batch is accepted or refused as a whole. If scoring or storing fails part-way, nothing from the
  batch is kept and it can be sent again.
- Accepted events and annotations are stored in `service.sqlite` in the run directory, so a
  restart rebuilds the same state. If the run's events change, the old file is set aside under
  another name, never overwritten, and brought back if those events return. A process still running
  on the old events is refused with `409` until restarted. After retraining on the same events,
  stored responses keep the model versions that produced them; `POST /replay/reset` clears them.
- Invalid input returns `422`.

Annotations are an analyst's notes. They are never used as labels for training or evaluation. The
application's Investigation tab reads and writes the same notes.

## Measured load

See [reports/load-test.md](../reports/load-test.md), produced by `scripts/load_test.py`.
