# TransXion: source and licence

- Dataset and generator: TransXion, https://github.com/chaos-max/TransXion (paper: arXiv 2604.17420).
- Licence: MIT, as released with the code.
- The files are not redistributed here. Clone the upstream repository with Git LFS (`tx.csv` is stored in LFS) and copy its `data/` folder so that these three files exist:

| File | Bytes |
|---|---|
| `data/TransXion/data/tx.csv` | 245,159,741 |
| `data/TransXion/data/person.csv` | 3,171,850 |
| `data/TransXion/data/merchant.csv` | 198,493 |

No code from the upstream repository is executed or imported by this project. The evasion edits in `src/amlgnn/edits.py` are re-implemented from the paper's description.
