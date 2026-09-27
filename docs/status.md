# Implementation status

| Part | Status |
| --- | --- |
| Synthetic generator, causal features, chronological evaluation | implemented and evaluated |
| Fixed-rule, tabular and graph-feature models | implemented and evaluated on synthetic data |
| Replay, alert queue, investigation, analyst notes and comparison views | implemented |
| IBM AML import and split records | implemented; tested on stand-in files only |
| Results on IBM AML data | not run: needs a local copy of the dataset |
| Directed graph neural network | implemented and evaluated on synthetic data (one setting, one seed) |
| Temporal memory model | implemented and evaluated on synthetic data (one setting) |
| Delayed-label and ablation experiments | run on synthetic data (three seeds) |
| HTTP service with online scoring | implemented and tested; no authentication |
| Data-quality and drift report | implemented; run on the demo data |
| Service load test | measured on one machine |
| Container image | built, run and checked locally; not published |
| Hosted preview | none |
| Incremental fine-tuning of the neural models as labels arrive | not implemented |
