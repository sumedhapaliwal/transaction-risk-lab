# Resource use

Measured with `uv run python scripts/measure_resources.py` on a 12-thread AMD64 desktop with
Windows 11, Python 3.12, two numerical threads. Synthetic data; one run per case, on a machine with
other work running, so treat timings as indicative.

| Case | Events | Feature seconds | Events per second | Graph model fit seconds | Peak process MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| standard | 22,840 | 2.3 | 9,815 | 1.0 | 238 |
| standard | 45,422 | 6.8 | 6,672 | 2.3 | 314 |
| standard | 91,000 | 11.4 | 7,999 | 2.7 | 465 |
| hub | 22,840 | 11.1 | 2,058 | 1.2 | 238 |

The hub case sends half of all events to one account, so that account stays at the 1,000-event cap.

Neural models on the 22,840-event demo data, same machine (`reports/demo-neural/manifest.json`):

| Model | Training | Scoring 9,438 events | Peak process MB |
| --- | ---: | ---: | ---: |
| Graph network (14 epochs run) | 17 s | 0.8 s | 473 |
| Temporal memory model (8 epochs run) | 28 s | 1.9 s | 407 |

Larger inputs have not been measured. Service latency under load is in
[reports/load-test.md](../reports/load-test.md).

What follows from this, and what does not:

- Peak memory grew by roughly 3 MB per 1,000 events above about 170 MB of fixed cost. Extending
  that line to 200,000 events (the default import window) suggests somewhat under 1 GB. This is an
  extrapolation, not a measurement.
- Feature time depends on how busy accounts are. IBM's account activity has not been measured.
- A full run also writes CSV files, fits two models and times replay latency, which the table does
  not include. Each run records its own stage times and peak memory in `resources.json`.
