"""``python -m gptme.guards check --format claude|codex|agy``."""

import sys

from .adapters import USAGE, main

if sys.argv[1:2] != ["check"]:
    print(USAGE, file=sys.stderr)
    sys.exit(1)
sys.exit(main(sys.argv[2:]))
