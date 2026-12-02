"""Behavioural cartography of two-player normal-form games.

Reference implementation for "On the Geometry of Games and Their Solvers".
"""
from .solvers import SOLVERS, SUMMARY_NAMES, conditions, initial_panel, simulate

__all__ = ["SOLVERS", "SUMMARY_NAMES", "conditions", "initial_panel", "simulate"]
__version__ = "1.0.0"
