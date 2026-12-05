# TransXion source reading note

The released TransXion code was read but not run. Paths are relative to `data/TransXion/`. The data facts quoted here come from `results/tables/audit_*.csv`.

## 1. Backbone amounts are rounded to 2 decimals, with a small random fee

- `txsim/LLMGraph/agent/transaction/transaction_agent.py:578` and `:580` write `"Amount Received": round(amount_received, 2)` and `"Amount Paid": round(amount_paid, 2)`. Every backbone transaction therefore has at most 2 decimals. This matches the data: `decimals_gt2` flags no backbone row (`audit_artifacts.csv`, `flagged_backbone = 0`).
- The fee is applied before that rounding:
  - In `txsim/LLMGraph/manager/transaction.py:1057-1058` the fee is `fee_rate = random.uniform(0.0, 0.01)` and `amount_received = amount_paid * (1 - fee_rate)`.
  - In the fallback at `transaction_agent.py:769-770` the fee rate is uniform in [0, 0.02].
  - The agent also defines fixed rates (same bank 0, same currency 0.1%, cross-currency 1.5%) at `transaction_agent.py:38-41`, used in `_calculate_amounts_with_exchange` (`:906-950`).
- So a backbone transaction is zero-fee only when the fee is zero or rounds away. The data agrees: 3.2% of backbone transactions above 10 have Amount Received = Amount Paid (`audit_facts.csv`).

## 2. Where unrounded amounts come from in the anomaly generator

- `aml-terraformer/src/aml_terraformer/tools/adjust.py:62-63` sets `new_amount_paid = original_amount_paid * amount_multiplier` and does the same for the received amount. Nothing is rounded afterwards. The multipliers are 0.9, 0.95, 1.05 and 1.1 (`pipeline/runner.py:605-608`).
  - This yields more than 2 decimals for any edge it touches.
  - It scales paid and received by the same factor, so it keeps their ratio and cannot by itself create Amount Received = Amount Paid.
- The intermediary tool copies the original row: `tools/inject.py:291` (`new_row = row.copy()`). The amounts pass through unchanged. Its timestamps step by `time_delta_seconds` ∈ {1, 5, 60} (`inject.py:287`, `runner.py:592`), so the hops of one chain fall 1 to 60 s apart.
- The split tool (`tools/split.py:147-168`) and the merge tool (`tools/merge.py:112-155`) only retarget endpoints. They leave amounts and timestamps as they are.
- The CSV writer (`io/csv_handler.py:84-120`) writes values with `DataFrame.to_csv` and no float formatting. An unrounded float therefore keeps its full repr in the released file.

**What the source does not settle:**
- `adjust` touches at most 3 edges per step (`runner.py:608`). Yet all 13,921 injected transactions have more than 2 decimals and all are zero-fee (`audit_facts.csv`: `injected_zero_fee_share = 1.0`). The released tools cannot produce both facts for every injected row.
- The more likely source is the step that turns the input laundering clusters into backbone-currency rows. If that step converts or scales amounts without rounding and writes Amount Received = Amount Paid, it would explain both facts.
  - `aml-terraformer/README.md:3` says the module implements "profile-conditioned embedding into the normal backbone" (pipeline Step 3).
  - No embedding code is in the released repository. A search of `src/` and `scripts/` for "embed" or "backbone" finds nothing relevant.
- The input clusters are described only as "labeled transaction data containing real money-laundering clusters" (`README.md:199`). Their source dataset is not named.

## 3. What the non-laundering injected transactions (companions) are

- No released tool creates a transaction with `Is Laundering = 0`:
  - `inject.py:291` copies the label of the edge it replaces, and that edge is laundering because its candidates are filtered by `Is Laundering == 1` (`core/candidates.py:73`).
  - `adjust`, `split` and `merge` keep labels.
  - `core/clusters.py:27` selects only the laundering rows of the input when it builds clusters.
- **The source therefore does not settle what the 9,280 companions are.**
- The data constrains them (`audit_injected_structure.csv`, `audit_injected_pair_joint.csv`):
  - There are 1.9996 companions per laundering transaction.
  - Every companion touches an account in a laundering case (`share_companions_touching_case_account = 1.0`).
  - 84% of companions lie on a pair that also has a laundering transaction. The median gap to the nearest laundering transaction on that pair is about 3 h (10,745 s).
  - 1,375 injected pairs carry companions only.
  - The most common pair pattern is 1 laundering + 2 companions (2,192 pairs), but only 39% of injected pairs have exactly twice as many companions as laundering transactions.
  - So the 2:1 ratio holds globally, not pair by pair.
- **Best-supported reading (a hypothesis, not confirmed by code):** companions are the non-laundering transactions of the input clusters' accounts. They are carried along and embedded in the same Step 3 as the laundering edges, which explains why they share the formatting and zero-fee artifacts.

## 4. Same-second twins

- 20.2% of injected transactions share a second and an account pair with another transaction, against 0.0001% of backbone transactions (`audit_facts.csv`).
- None of the released tools gives two edges on the same pair the same second:
  - Intermediary hops differ by at least 1 s.
  - `merge` can make two edges share a pair, but only if they already shared a timestamp.
- The source does not settle where the twins come from.

## Consequence for the thesis

All three artifacts (decimal count, zero fee, same-second twins) mark the injected set and not laundering itself. The code supports this as far as it goes, and the data confirms it: `decimals_gt2` has precision 1.0 for `injected` and 0.333 for `y`. Stage B (laundering vs companion) gets no help from the artifacts.
