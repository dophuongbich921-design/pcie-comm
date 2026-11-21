"""Compatibility alias; the implementation lives in the shared/peer module."""

import sys
from .._ag_rs import topology as _module

sys.modules[__name__] = _module
