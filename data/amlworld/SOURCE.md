# IBM AMLWorld HI-Small: source and licence

- Dataset: "IBM Transactions for Anti Money Laundering (AML)", Kaggle, owner Erik Altman (`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`).
- Licence shown on the dataset page: Community Data License Agreement - Sharing - Version 1.0 (CDLA-Sharing-1.0).
- Downloaded through Kaggle's public download endpoint. Only the three HI-Small files were taken.
- Papers the dataset page asks users to cite: Altman et al., "Realistic Synthetic Financial Transactions for Anti-Money Laundering Models", NeurIPS 2023 (arXiv 2306.16424); Egressy et al., "Provably Powerful Graph Neural Networks for Directed Multigraphs" (arXiv 2306.11586).

## Files (not committed to git)

| File | Bytes | SHA-256 |
|---|---|---|
| `HI-Small_Trans.csv` | 475,664,283 | `b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040` |
| `HI-Small_accounts.csv` | 34,053,187 | `786808526e33cfc441212dd6fccda7edfc24172149bed59c6ef59b186836b014` |
| `HI-Small_Patterns.txt` | 323,844 | `2c546b5ce6009e73851f0139af053cf845f08bf92f3bc82fe1eb937dec2ef39b` |

Byte sizes match the Kaggle file listing. `HI-Small_Trans.csv` has 5,078,345 transactions, of which 5,177 are labelled laundering.

## What the licence means for this repository

- Using, modifying and analysing the data is allowed.
- If the data, or a modified copy of it, is published, it must be shared under the same licence with the licence text included. The repository therefore contains neither the CSV files nor any data derived from them, only summary results.
- Results of analysis (models, metrics, figures) are not covered by the sharing condition.
