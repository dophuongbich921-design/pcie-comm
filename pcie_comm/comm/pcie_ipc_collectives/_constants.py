"""Compatibility alias; the implementation lives in the shared/peer module."""

import sys
from ..runtime import constants as _module

sys.modules[__name__] = _module
