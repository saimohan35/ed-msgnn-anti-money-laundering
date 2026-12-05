| source | dataset | model | variant | n_seeds | ap | auc | f1 | recall@0.5% | recall@fpr1% | case_level.recall@0.5% |
|---|---|---|---|---|---|---|---|---|---|---|
| this work | amlworld | rule_ach | notail | 1 | 0.006 | 0.869 | 0.014 | 0.037 | 0.000 | 0.076 |
| this work | amlworld | rule_tail | notail | 1 | 0.001 | 0.500 | 0.002 | 0.004 | 0.000 | 0.007 |
| this work | amlworld | xgb_edge | notail | 3 | 0.079 ± 0.001 | 0.924 ± 0.001 | 0.145 ± 0.003 | 0.349 ± 0.004 | 0.444 ± 0.001 | 0.311 ± 0.005 |
| this work | amlworld | lgbm_all | notail | 3 | 0.441 ± 0.008 | 0.983 ± 0.001 | 0.437 ± 0.013 | 0.679 ± 0.009 | 0.795 ± 0.005 | 0.622 ± 0.011 |
| this work | amlworld | multi_pna | notail | 3 | 0.354 ± 0.026 | 0.980 ± 0.001 | 0.388 ± 0.016 | 0.625 ± 0.013 | 0.717 ± 0.011 | 0.591 ± 0.032 |
| this work | amlworld | seq_pretrained | notail | 3 | 0.193 ± 0.019 | 0.977 ± 0.000 | 0.253 ± 0.005 | 0.497 ± 0.008 | 0.651 ± 0.009 | 0.459 ± 0.006 |
| this work | amlworld | edmsgnn_nosem | notail | 3 | 0.194 ± 0.045 | 0.975 ± 0.003 | 0.239 ± 0.039 | 0.473 ± 0.058 | 0.616 ± 0.081 | 0.414 ± 0.064 |
| this work | amlworld | rule_ach | default | 1 | 0.011 | 0.892 | 0.023 | 0.035 | 0.000 | 0.098 |
| this work | amlworld | rule_tail | default | 1 | 0.217 | 0.682 | 0.004 | 0.366 | 0.364 | 0.198 |
| this work | amlworld | xgb_edge | default | 3 | 0.189 ± 0.005 | 0.949 ± 0.000 | 0.264 ± 0.012 | 0.465 ± 0.006 | 0.566 ± 0.003 | 0.341 ± 0.009 |
| this work | amlworld | lgbm_all | default | 3 | 0.653 ± 0.006 | 0.989 ± 0.001 | 0.619 ± 0.008 | 0.776 ± 0.005 | 0.868 ± 0.004 | 0.606 ± 0.003 |
| this work | amlworld | multi_pna | default | 3 | 0.576 ± 0.024 | 0.987 ± 0.001 | 0.570 ± 0.016 | 0.729 ± 0.008 | 0.812 ± 0.011 | 0.588 ± 0.023 |
| this work | amlworld | seq_pretrained | default | 3 | 0.403 ± 0.016 | 0.985 ± 0.000 | 0.422 ± 0.002 | 0.617 ± 0.003 | 0.765 ± 0.010 | 0.480 ± 0.007 |
| this work | amlworld | edmsgnn_nosem | default | 3 | 0.426 ± 0.042 | 0.983 ± 0.002 | 0.407 ± 0.033 | 0.602 ± 0.037 | 0.736 ± 0.057 | 0.426 ± 0.051 |
| Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI | amlworld (published) | LightGBM+GFs | published | – | – | – | 0.629 | – | – | – |
| Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI | amlworld (published) | XGBoost+GFs | published | – | – | – | 0.632 | – | – | – |
| Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI | amlworld (published) | GIN | published | – | – | – | 0.287 | – | – | – |
| Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI | amlworld (published) | PNA | published | – | – | – | 0.568 | – | – | – |
| Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI | amlworld (published) | Multi-GIN | published | – | – | – | 0.572 | – | – | – |
| Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI | amlworld (published) | Multi-GIN+EU | published | – | – | – | 0.648 | – | – | – |
| Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI | amlworld (published) | Multi-PNA | published | – | – | – | 0.646 | – | – | – |
| Egressy et al. 2024 (Multi-GNN), Table 2, AML Small HI | amlworld (published) | Multi-PNA+EU | published | – | – | – | 0.682 | – | – | – |
| TransXion paper, Table 2, AMLWorld (variant not stated) | amlworld (published) | LightGBM | published | – | 0.137 | 0.855 | 0.257 | – | – | – |
| TransXion paper, Table 2, AMLWorld (variant not stated) | amlworld (published) | XGBoost | published | – | 0.376 | 0.963 | 0.405 | – | – | – |
| TransXion paper, Table 3, AMLWorld (variant not stated) | amlworld (published) | Multi-GIN | published | – | 0.638 | 0.986 | 0.637 | – | – | – |
| TransXion paper, Table 3, AMLWorld (variant not stated) | amlworld (published) | Multi-GIN+EU | published | – | 0.505 | 0.982 | 0.652 | – | – | – |
| TransXion paper, Table 3, AMLWorld (variant not stated) | amlworld (published) | Multi-PNA | published | – | 0.631 | 0.983 | 0.628 | – | – | – |
| TransXion paper, Table 3, AMLWorld (variant not stated) | amlworld (published) | Multi-PNA+EU | published | – | 0.672 | 0.985 | 0.709 | – | – | – |
| TransXion paper, Table 3, AMLWorld (variant not stated) | amlworld (published) | Multi-GAT | published | – | 0.395 | 0.979 | 0.452 | – | – | – |

Protocol differences. This work: HI-Small, 60/20/20 split by time on the transaction table; every model is scored by amlgnn.evaluate on the full test split ('default') and on the test rows up to the last day with at least 10,000 transactions ('notail', the cross-model comparison); F1 is the minority-class F1 at the threshold that maximises F1 on validation; SANITISED inputs with currency-standardised amounts and no profiles. Multi-GNN: AML Small HI, 60-20-20 temporal split, minority-class F1 only, graph-mining features for the GBT rows, no time-tail handling is described in the text read here, and the threshold rule is not stated there. TransXion paper: AMLWorld variant not stated, chronological 6:2:2 split, edge features only, F1 definition and threshold rule not stated. Published rows are therefore reference points, not like-for-like baselines.
