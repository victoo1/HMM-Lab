"""JSON-safe conversion: non-finite numbers become null (SPEC.md section 4).

Callers pair nullable arrays with explicit status fields or masks so a null is never
ambiguous: in log arrays null means log 0 = -inf (zero probability).
"""

from __future__ import annotations

import math

import numpy as np


def num(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def arr(a):
    """Nested lists with non-finite floats replaced by None."""
    a = np.asarray(a)
    if a.dtype.kind in "iub":
        return a.tolist()
    if a.ndim == 0:
        return num(a)
    return [arr(v) for v in a] if a.ndim > 1 else [num(v) for v in a]
