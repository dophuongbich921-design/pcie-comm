"""Shared CUDA IPC ownership, lifecycle, constants and physical topology.

Keep this package independent of collective policies and tuners. Operator
modules depend on the runtime; the runtime never imports an operator.
"""
