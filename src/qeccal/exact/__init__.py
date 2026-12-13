"""Exact posterior under a DEM for small instances (<= 26 bits), the reference soft output."""
from .posterior import MAX_BITS, ExactPosterior, mechanisms

__all__ = ["MAX_BITS", "ExactPosterior", "mechanisms"]
