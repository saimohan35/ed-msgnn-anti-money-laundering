"""Build the canonical TransXion tables, then run the audit and leakage probe."""

import sys

from amlgnn import audit, data

if __name__ == "__main__":
    data.main(sys.argv[1:])
    audit.main(sys.argv[1:])
