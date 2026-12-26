"""Deterministic Coulomb failure criticality (C) plane selection and misfit inversion."""
from __future__ import annotations

import math

from common import (
    MethodSpec,
    PreparedCatalog,
    failure_criticality,
    solve_catalog,
    solve_prepared_dataset,
)
from numba import njit


METHOD_SPEC = MethodSpec(
    key="C", display="C", module=__name__, uses_mu=True,
    result_file="test_C.xlsx",
)


@njit(cache=True, fastmath=True, inline="always")
def plane_criticality(sigma_n, tau, mu):
    """Normalized Coulomb failure criticality C in [0, 1]."""
    return failure_criticality(sigma_n, tau, mu)


@njit(cache=True, fastmath=True, inline="always")
def event_loss(cos1, sig1, tau1, cos2, sig2, tau2, mu, pore, beta, kappa, prior1, prior2):
    """Select the plane with larger C, then return its slip misfit angle (deg)."""
    selected_cos = cos1 if plane_criticality(sig1, tau1, mu) >= plane_criticality(sig2, tau2, mu) else cos2
    return math.degrees(math.acos(min(1.0, max(-1.0, selected_cos))))


def solve(eq6, **kwargs):
    return solve_catalog(eq6, METHOD_SPEC, **kwargs)


def solve_prepared(
    prepared: PreparedCatalog, *, perturbation_seed=None, mu_grid=None,
    pore_pressure_grid=None,
):
    return solve_prepared_dataset(
        prepared, METHOD_SPEC, mu_grid=mu_grid,
        pore_pressure_grid=pore_pressure_grid,
    )
