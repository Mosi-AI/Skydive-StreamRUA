"""MuJoCo X5 geometry and the shared object-independent kinematics."""

from .x5 import BASES, TCP, ik

OPEN = 0.044

__all__ = ["BASES", "OPEN", "TCP", "ik"]
