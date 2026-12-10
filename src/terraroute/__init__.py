"""TerraRoute: calibrated, support-aware transformation-risk estimation.

Rubric element: Infrastructure.

AI-tool use (course disclosure): Under author direction (Marston Ward and Dennis
Johnson), AI coding assistants (Claude via Claude Code, Gemini, GitHub Copilot,
and Codex) assisted with code scaffolding, verification checks, and docstring
drafting across this package; the authors reviewed and verified all code and
results.
"""

__version__ = "0.1.0"

from terraroute.budgets import add_joint_pass
from terraroute.model import TerraRouteConfig, TerraRouteModel
from terraroute.policy import RoutingDecision, select_plan

__all__ = [
    "RoutingDecision",
    "TerraRouteConfig",
    "TerraRouteModel",
    "__version__",
    "add_joint_pass",
    "select_plan",
]
