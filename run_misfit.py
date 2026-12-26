"""Wallace-Bott angular-misfit inversion method."""
from __future__ import annotations

import math

from common import MethodSpec, PreparedCatalog, solve_catalog, solve_prepared_dataset
from numba import njit

METHOD_SPEC = MethodSpec(
    key="misfit", display="misfit", module=__name__,
    result_file="test_misfit.xlsx",
)


@njit(cache=True, fastmath=True, inline="always")
def event_loss(cos1, sig1, tau1, cos2, sig2, tau2, mu, pore, beta, kappa, prior1, prior2):
    selected_cos = max(cos1, cos2)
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
