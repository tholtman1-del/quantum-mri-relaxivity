"""Classical ground-truth engine (goal G1): exact density-matrix / Lindblad spin dynamics."""

from .analysis import (
    FitResult,
    RelaxivityResult,
    fid_spectrum,
    fit_exponential_decay,
    fit_inversion_recovery,
    fit_t2_echo,
    fit_t2_star,
    linear_relaxivity,
    normalized_rmse,
)
from .hamiltonian import SpinSystem
from .lindblad import EvolutionResult, LindbladSolver
from .models import heisenberg_chain, lactate, single_spin, water_gd_cluster
from .relaxivity import RelaxivitySeries, relaxivity_series
from .sequences import (
    MagnetizationCurve,
    equilibrium_state,
    magnetization_observables,
    make_solver,
    simulate_fid,
    simulate_inversion_recovery,
    simulate_spin_echo,
)

__all__ = [
    "EvolutionResult",
    "FitResult",
    "LindbladSolver",
    "MagnetizationCurve",
    "RelaxivityResult",
    "RelaxivitySeries",
    "SpinSystem",
    "equilibrium_state",
    "fid_spectrum",
    "fit_exponential_decay",
    "fit_inversion_recovery",
    "fit_t2_echo",
    "fit_t2_star",
    "heisenberg_chain",
    "lactate",
    "linear_relaxivity",
    "magnetization_observables",
    "make_solver",
    "normalized_rmse",
    "relaxivity_series",
    "simulate_fid",
    "simulate_inversion_recovery",
    "simulate_spin_echo",
    "single_spin",
    "water_gd_cluster",
]
