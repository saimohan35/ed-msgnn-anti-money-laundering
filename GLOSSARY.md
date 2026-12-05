# Glossary

Terms used in the code, tables and figures of this repository.

## Language

### Transactions

**Backbone transaction**:
An ordinary simulated transaction that was part of the dataset before any laundering activity was inserted.

**Injected transaction**:
One of the 13,921 transactions inserted into the backbone by the dataset's laundering generator, whether or not it is labelled laundering.

**Laundering transaction**:
An injected transaction carrying the dataset's laundering label.

**Companion transaction**:
An injected transaction that is not labelled laundering. The dataset paper does not name these; the term is introduced here.

**Case**:
One connected group of accounts linked by laundering transactions.

### Data views

**RAW view**:
The dataset as published, including the fields that reveal injected transactions.

**SANITISED view**:
The dataset with amounts rounded to two decimals, the received-amount field removed and time reduced to the minute. The headline evaluation setting.

### Evaluation stages

**Stage A**:
Separating injected transactions from backbone transactions.

**Stage B**:
Separating laundering transactions from companion transactions within the injected set.
