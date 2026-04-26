"""Pruebas del módulo de redes."""

import numpy as np

from seir_yucatan.network.model import NetworkSEIRModel, State


def test_reproducibility():
    r1 = NetworkSEIRModel(n=300, seed=1).simulate(days=50, initial_infected=3)
    r2 = NetworkSEIRModel(n=300, seed=1).simulate(days=50, initial_infected=3)
    assert r1.counts["I"].equals(r2.counts["I"])


def test_population_conservation():
    result = NetworkSEIRModel(n=500, seed=2).simulate(days=60, initial_infected=5)
    total = result.counts[["S", "E", "I", "R"]].sum(axis=1)
    assert (total == 500).all()


def test_states_are_valid():
    result = NetworkSEIRModel(n=300, seed=3).simulate(days=30, initial_infected=5)
    assert set(np.unique(result.final_states)).issubset({State.S, State.E, State.I, State.R})


def test_mobility_reduces_attack_rate():
    """Restringir movilidad reduce el attack rate (ceteris paribus)."""
    high = NetworkSEIRModel(n=500, beta=0.5, seed=4).simulate(
        days=80, initial_infected=5, mobility=np.ones(81)
    )
    low = NetworkSEIRModel(n=500, beta=0.5, seed=4).simulate(
        days=80, initial_infected=5, mobility=np.full(81, 0.2)
    )
    assert low.attack_rate <= high.attack_rate + 0.1  # margen estocástico


def test_no_epidemic_with_zero_beta():
    r = NetworkSEIRModel(n=300, beta=0.0, seed=5).simulate(days=80, initial_infected=3)
    # Los iniciales se recuperan pero nadie más se infecta
    assert r.counts["S"].iloc[-1] == 297
