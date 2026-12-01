# src/MLJ/physics/distributions.py
"""Energetic disorder distributions for State.

A distribution is called as f(state=..., x=...): it gets the State (for state.energy,
state.disorder_sigma, ...) and the energy grid x in eV, and returns one weight per point of x.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

from MLJ.physics.basics import gaussian, gaussian_norm

if TYPE_CHECKING:  # only for type checkers / IDEs, never executed at runtime
    from MLJ.physics.state import State


class DistributionFunction(Protocol):
    """Signature every disorder distribution must have."""

    def __call__(self, state: State, x: np.ndarray) -> np.ndarray: ...


def single_value(state: State, x: np.ndarray) -> np.ndarray:
    """No disorder: weight 1 for every point (used when disorder_sigma is 0)."""
    return np.ones_like(x, dtype=float)


def gaussian_distribution(state: State, x: np.ndarray) -> np.ndarray:
    """Default: normalised Gaussian around `state.energy` with width `state.disorder_sigma`."""
    return gaussian_norm(x, state.energy, state.disorder_sigma)


def gaussian_distribution_nonnorm(state: State, x: np.ndarray) -> np.ndarray:
    """Gaussian around `state.energy` with width `state.disorder_sigma`, peak height 1 instead of area 1."""
    return gaussian(x, state.energy, state.disorder_sigma)
