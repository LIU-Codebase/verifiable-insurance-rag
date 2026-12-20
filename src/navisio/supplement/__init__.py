"""Review-only report supplements (WP3 Experiments A and B with safeguards).

Integration decision A (19 Dec 2026): safe for optional review use, not for
autonomous contractual decisions.  Nothing here mutates the frozen deterministic
facts, comparisons or evidence ranking; every candidate fact keeps
``customer_applicability = "unknown"`` and ``review_status = "needs_review"``.
"""

from . import provisions
from .calculations import augment
from .scope import supplement

__all__ = ["augment", "provisions", "supplement"]
