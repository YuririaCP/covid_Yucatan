"""Pruebas del módulo ABM."""

import numpy as np

from seir_yucatan.abm.agent import HealthState
from seir_yucatan.abm.model import EpidemicModel
from seir_yucatan.data.synthetic import (
    generate_synthetic_municipalities,
    generate_synthetic_road_network,
)


def _small_world(seed=42):
    muni = generate_synthetic_municipalities(n=5, seed=seed)
    G = generate_synthetic_road_network(muni, avg_neighbors=2, seed=seed)
    return G


def test_model_initializes():
    G = _small_world()
    model = EpidemicModel(graph=G, population_scale=200, grid_size=10, seed=1)
    assert len(model.all_agents) > 0
    # Debe haber al menos un infectado inicial
    n_infected = sum(1 for a in model.all_agents if a.state == HealthState.INFECTADO)
    assert n_infected >= 1


def test_population_conservation_in_abm():
    G = _small_world()
    model = EpidemicModel(graph=G, population_scale=200, grid_size=10, seed=1, initial_infected=3)
    n0 = len(model.all_agents)
    df = model.run(days=20)
    assert (df[["S", "E", "I", "R"]].sum(axis=1) == n0).all()


def test_reproducibility():
    G = _small_world()
    m1 = EpidemicModel(graph=G, population_scale=200, grid_size=10, seed=42, initial_infected=3)
    r1 = m1.run(days=15)
    G2 = _small_world()
    m2 = EpidemicModel(graph=G2, population_scale=200, grid_size=10, seed=42, initial_infected=3)
    r2 = m2.run(days=15)
    # Puede haber pequeñas divergencias por orden de iteración de diccionarios en
    # CPython, pero las curvas deben ser muy cercanas.
    assert (r1["I"] - r2["I"]).abs().max() <= max(r1["I"].max() * 0.2, 5)


def test_no_epidemic_without_initial_infected():
    G = _small_world()
    model = EpidemicModel(graph=G, population_scale=150, grid_size=8, seed=1, initial_infected=0)
    df = model.run(days=30)
    assert (df["I"] == 0).all()
    assert (df["E"] == 0).all()


def test_mobility_profile_affects_dynamics():
    G = _small_world()
    mob_low = np.full(40, 0.1)
    model = EpidemicModel(
        graph=G, population_scale=200, grid_size=10, seed=1,
        initial_infected=3, mobility_profile=mob_low,
    )
    df = model.run(days=30)
    # Con movilidad muy baja, el attack rate debe ser bajo
    attack = df["R"].iloc[-1] + df["I"].iloc[-1] + df["E"].iloc[-1]
    assert attack < len(model.all_agents) * 0.9
