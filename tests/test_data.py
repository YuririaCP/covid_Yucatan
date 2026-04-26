"""Pruebas del módulo de datos."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from seir_yucatan.data.loaders import load_yucatan_cases, mobility_from_cases_heuristic
from seir_yucatan.data.synthetic import (
    generate_synthetic_cases,
    generate_synthetic_mobility,
    generate_synthetic_municipalities,
    generate_synthetic_road_network,
)


def test_synthetic_cases_shape_and_invariants():
    df = generate_synthetic_cases(n_days=200, seed=1)
    assert len(df) == 200
    assert (df["casos_diarios"] >= 0).all()
    assert (df["casos_acumulados"].diff().dropna() >= 0).all()
    assert df["fecha"].is_monotonic_increasing


def test_synthetic_cases_reproducibility():
    a = generate_synthetic_cases(n_days=50, seed=7)
    b = generate_synthetic_cases(n_days=50, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_mobility_in_range():
    mob = generate_synthetic_mobility(n_days=300, seed=1)
    assert (mob["indice_movilidad"] >= 0.1).all()
    assert (mob["indice_movilidad"] <= 1.1).all()


def test_synthetic_municipalities_population_sums():
    muni = generate_synthetic_municipalities(n=15, total_population=1_000_000, seed=3)
    assert len(muni) == 15
    assert muni["poblacion"].sum() == pytest.approx(1_000_000, rel=0.01)
    assert muni["cve_mun"].is_unique


def test_synthetic_road_network_connectivity():
    muni = generate_synthetic_municipalities(n=15, seed=3)
    G = generate_synthetic_road_network(muni, avg_neighbors=3, seed=3)
    assert G.number_of_nodes() == 15
    assert G.number_of_edges() > 0
    for _, _, d in G.edges(data=True):
        assert 0.0 <= d["peso"] <= 1.0


def test_load_yucatan_cases_real(tmp_path: Path):
    """Si el CSV real está presente en data/raw, validar que lo parsea."""
    raw_csv = Path(__file__).parent.parent / "data" / "raw" / "Casos_Diarios_Yucatan_Confirmados_20230625.csv"
    if not raw_csv.exists():
        pytest.skip("CSV real no disponible")
    df = load_yucatan_cases(raw_csv, cve_ent="31")
    assert len(df) > 500
    assert df["poblacion"].iloc[0] == 2_259_098
    assert df["casos_acumulados"].is_monotonic_increasing
    assert (df["casos_diarios"] >= 0).all()


def test_mobility_heuristic_bounds():
    cases = generate_synthetic_cases(n_days=100, seed=1)
    mob = mobility_from_cases_heuristic(cases, window=7, min_mobility=0.3)
    assert (mob["indice_movilidad"] >= 0.3).all()
    assert (mob["indice_movilidad"] <= 1.0).all()
