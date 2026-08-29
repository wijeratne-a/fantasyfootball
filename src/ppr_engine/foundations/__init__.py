"""Research foundations: PIT, identity, opportunity, injuries, routes, team context,
TD priors, rookies, external projections, draft simulation, post-draft, explainability.

Isolated from pick, apply-2026, DraftScore writers, promotion writers, and FSE fetch.
"""

from __future__ import annotations

from ppr_engine.foundations.feature_catalog import AUTHORIZED_IDENTITY, catalog
from ppr_engine.foundations.provenance import envelope

__all__ = ["AUTHORIZED_IDENTITY", "catalog", "envelope"]
