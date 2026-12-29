"""Kernels of other projects, as they were published. Importing this package puts them on the path under their own names;
sources and licenses are in THIRD_PARTY_LICENSES.md."""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
