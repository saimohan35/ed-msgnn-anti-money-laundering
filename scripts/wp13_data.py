"""Build the AMLWorld HI-Small tables, then run the artefact audit and rule baselines."""

import sys

from amlgnn import audit_amlworld, data

if __name__ == "__main__":
    data.main(["--dataset", "amlworld"])
    audit_amlworld.main(sys.argv[1:])
