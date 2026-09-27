# Installation and operation

## Requirements

[uv](https://docs.astral.sh/uv/), which installs Python 3.12 if needed. The demo needs no GPU, API
key or data download. Developed and measured on Windows 11; the CI workflow also targets Linux.

## Setup

```
uv sync                  # demo, application, HTTP service, tests
uv sync --extra graph    # adds CPU PyTorch and PyTorch Geometric for the neural models
```

The optional extra is large. On Linux the lockfile takes PyTorch from the CPU package index.

## Commands

| Command | What it does |
| --- | --- |
| `transaction-risk demo` | prepare missing artefacts, then serve the app on port 8501 |
| `transaction-risk generate`, `train`, `evaluate` | the same steps one at a time |
| `transaction-risk replay --as-of <time>` | stream events through a saved model |
| `transaction-risk train-gnn`, `train-temporal` | add a neural model to a trained run |
| `transaction-risk experiments` | the delayed-label and ablation matrix |
| `transaction-risk monitor` | data-quality and drift report |
| `transaction-risk serve` | HTTP service on port 8001 ([api.md](api.md)) |
| `transaction-risk import-ibm --source <file>` | import a local IBM AML CSV ([data.md](data.md)) |

Prefix each with `uv run`. Most accept `--run-dir` (default `artifacts/demo`).

## Container

```
docker build -t transaction-risk-lab .
docker run --rm -p 127.0.0.1:8501:8501 transaction-risk-lab
```

The image holds the demo run, so starting it trains nothing. It does not include the neural models.
The image was built and run on Docker 29.6.2 (Linux engine on Windows): the application and the
service each reached a healthy state, the models trained in the image reproduced the published
test results to within floating-point rounding (about 1e-13), and scores returned by the service for
held-out events matched the saved predictions to the same tolerance.

Publish ports to the loopback address only. The application and the service have no
authentication, and the application lets any visitor add analyst notes, so neither is suitable for
public hosting as it stands.

## Checks

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run python scripts/release_check.py
```

## Troubleshooting

- *No trained run found*: run `uv run transaction-risk demo --no-serve`.
- *Imported data* message from `demo --rebuild`: use `train` and `evaluate` on that run directory.
- A port in use: pass `--port`.
- Saved boosted-tree models are pickle files. Load only ones you created.
