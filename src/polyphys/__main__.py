"""Allow ``python -m polyphys``."""

import sys

from .cli import main

sys.exit(main())
