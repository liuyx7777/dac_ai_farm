"""Role-based access control enforcing the farm's non-negotiable guardrails.

Per the spec, Money-Making Agents must never be able to change the survival
bar, score their own performance, allocate themselves more resources, deploy
their own ideas, touch live trading, hide failed tests, or modify evaluation
data/results. Two independent layers enforce this:

1. Structural: agents only ever receive an ``AgentContext`` (see agent.py),
   which holds no reference to any manager-only object at all.
2. Explicit: every sensitive method below is decorated with ``@manager_only``
   and refuses to run unless invoked with ``caller=Role.MANAGER``. Only
   ``ManagerAgent`` ever holds and passes that role.

Layer 2 exists so the boundary is testable (see tests/test_permissions.py)
and so it fails loudly if layer 1 is ever weakened by a future change.
"""
from __future__ import annotations

from enum import Enum
from functools import wraps


class Role(Enum):
    AGENT = "agent"
    MANAGER = "manager"


class GovernanceError(Exception):
    """Raised when a caller without sufficient privilege invokes a manager-only operation."""


def manager_only(fn):
    @wraps(fn)
    def wrapper(*args, caller: Role = Role.AGENT, **kwargs):
        if caller is not Role.MANAGER:
            raise GovernanceError(
                f"{fn.__qualname__} may only be invoked by the Manager Agent "
                f"(got caller={caller.value!r}). Money-Making Agents cannot set "
                f"the survival bar, score themselves, allocate their own "
                f"resources, write evaluation results, or submit ideas to the "
                f"platform directly."
            )
        return fn(*args, **kwargs)

    return wrapper
