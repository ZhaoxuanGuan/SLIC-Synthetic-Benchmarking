"""Deterministic Vavrycuk (2014) fault-instability (I) plane selection and misfit inversion."""
from __future__ import annotations

import math

from common import MethodSpec, PreparedCatalog, solve_catalog, solve_prepared_dataset
from numba import njit

METHOD_SPEC = MethodSpec(
    key="Instability", display="Instability", module=__name__, uses_mu=True,
    result_file="test_Instability.xlsx",
)


@njit(cache=True, fastmath=True, inline="always")
def plane_score(sigma_n, tau, mu):
    value = (tau - mu * (sigma_n - 1.0)) / (mu + math.sqrt(1.0 + mu * mu))
    return min(1.0, max(0.0, value))


@njit(cache=True, fastmath=True, inline="always")
def event_loss(cos1, sig1, tau1, cos2, sig2, tau2, mu, pore, beta, kappa, prior1, prior2):
    selected_cos = cos1 if plane_score(sig1, tau1, mu) >= plane_score(sig2, tau2, mu) else cos2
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
