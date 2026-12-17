"""Stateful, resource-limited Python cell execution for agents and evaluation harnesses."""

from .policy import SandboxPolicy
from .protocol import CellResult, SandboxError, Status
from .session import Sandbox

__all__ = ["CellResult", "Sandbox", "SandboxError", "SandboxPolicy", "Status"]
__version__ = "0.1.0"
