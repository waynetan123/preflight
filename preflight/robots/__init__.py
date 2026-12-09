"""Robots: compile tool calls into trajectories, and play trajectories in a simulation."""

from .tabletop_arm import CompileError, TabletopArm
from .trajectory import Trajectory, WeldEvent, trapezoid, trapezoid_duration

__all__ = ["CompileError", "TabletopArm", "Trajectory", "WeldEvent", "trapezoid", "trapezoid_duration"]
