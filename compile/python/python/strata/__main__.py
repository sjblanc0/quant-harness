"""``python -m strata compile day-1.strata``, where the harness is not installed."""

import sys

from . import cli

said, code = cli(sys.argv[1:])
print(said, end="", file=sys.stderr if code else sys.stdout)
sys.exit(code)
