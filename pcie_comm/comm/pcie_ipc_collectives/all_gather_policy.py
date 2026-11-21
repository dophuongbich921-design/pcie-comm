"""Compatibility alias; the implementation lives in the shared/peer module."""

import sys
from .. import pcie_ipc_ag_policy as _module

sys.modules[__name__] = _module
