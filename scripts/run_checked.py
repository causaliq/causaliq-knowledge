# generated from causaliq@70636fae2d2bad6c3ee5028ba59e3554667f2e10 src/causaliq/devtools/templates.py - do not edit
"""Run a command and record its exit code."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "_vendor"))

from causaliq_devtools.run_checked import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
