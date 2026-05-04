# References

No source code from another repository is copied or adapted here. The entries below informed the
design.

| Source | Kind of use | Licence as stated by the source (checked December 2026) |
| --- | --- | --- |
| [IBM-Labs/AML-Data](https://github.com/IBM-Labs/AML-Data) | Conceptual: a synthetic, labelled transaction dataset for laundering research. Not used by this release. | Repository Apache-2.0; data CDLA-Sharing-1.0 |
| Altman et al., [Realistic Synthetic Financial Transactions for Anti-Money Laundering Models](https://arxiv.org/abs/2306.16424) | Conceptual: laundering motifs such as fan-in, fan-out, cycle, scatter-gather and gather-scatter. | Paper |
| [IBM-Labs/Multi-GNN](https://github.com/IBM-Labs/Multi-GNN) | Conceptual: treating each transfer as a directed edge in a multigraph. No graph neural network is implemented in this release. | Apache-2.0 |

Runtime libraries (scikit-learn, pandas, NumPy, NetworkX, Plotly, Streamlit) are installed as
dependencies; see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
