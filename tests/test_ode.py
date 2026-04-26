"""Pruebas del módulo EDO."""

import numpy as np
import pytest

from seir_yucatan.data.synthetic import generate_synthetic_cases, generate_synthetic_mobility
from seir_yucatan.ode.fitting import compute_r0, fit_to_cases
from seir_yucatan.ode.model import SEIRModel


def test_population_conservation():
    """La suma S+E+I+H+R+D debe mantenerse constante (población cerrada)."""
    model = SEIRModel(N=100_000, beta=0.4)
    sol = model.simulate(days=200, initial_exposed=5)
    total = sol.S + sol.E + sol.I + sol.H + sol.R + sol.D
    np.testing.assert_allclose(total, 100_000, rtol=1e-4)


def test_non_negativity():
    """Ningún compartimento debe volverse negativo."""
    model = SEIRModel(N=50_000, beta=0.6)
    sol = model.simulate(days=300, initial_exposed=10)
    for comp in (sol.S, sol.E, sol.I, sol.H, sol.R, sol.D):
        assert (comp >= -1e-6).all()


def test_disease_free_equilibrium_when_R0_low():
    """Con β muy baja (R0 < 1) la epidemia no despega."""
    model = SEIRModel(N=10_000, beta=0.02, gamma=0.2)
    sol = model.simulate(days=365, initial_exposed=5)
    # Pocos individuos acaban infectados
    assert sol.R[-1] < 500  # <5% de la población
    assert model.R0 < 1.0


def test_epidemic_grows_when_R0_high():
    """Con R0 alto la epidemia despega y la mayoría se infecta eventualmente."""
    model = SEIRModel(N=10_000, beta=0.8, gamma=0.1)
    sol = model.simulate(days=365, initial_exposed=10)
    assert model.R0 > 2.0
    assert sol.R[-1] > 3_000


def test_mobility_reduces_epidemic():
    """Movilidad baja reduce el pico epidémico."""
    base = SEIRModel(N=10_000, beta=0.6).simulate(days=200, initial_exposed=10)
    low_mob = np.full(201, 0.3)
    restricted = SEIRModel(N=10_000, beta=0.6).simulate(
        days=200, initial_exposed=10, mobility=low_mob
    )
    assert restricted.I.max() < base.I.max()


def test_compute_r0():
    model = SEIRModel(N=10_000, beta=0.5, gamma=0.1, eta=0.0)
    assert compute_r0(model.parameters) == pytest.approx(5.0)


def test_fit_to_synthetic_recovers_plausible_beta():
    cases = generate_synthetic_cases(n_days=120, population=100_000, peak_day=60, peak_daily=100, seed=1)
    model, result = fit_to_cases(cases, population=100_000)
    assert result.success
    assert 0.05 <= result.beta <= 1.5
    assert result.r_squared > 0.5


def test_to_frame_has_date_column():
    sol = SEIRModel(N=1_000).simulate(days=10)
    df = sol.to_frame(start_date="2020-03-15")
    assert "fecha" in df.columns
    assert len(df) == 11
