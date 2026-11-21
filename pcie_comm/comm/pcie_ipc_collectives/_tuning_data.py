"""Compatibility alias; the implementation lives in the shared/peer module."""

import sys
from .. import tuning_data as _module

sys.modules[__name__] = _module
