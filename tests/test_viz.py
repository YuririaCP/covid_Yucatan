"""Smoke tests de visualización (sin mostrar ventanas)."""

import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from seir_yucatan.ode.model import SEIRModel
from seir_yucatan.viz.plots import (
    plot_fit_vs_data,
    plot_network,
    plot_scenario_comparison,
    plot_seir_curves,
)


def test_plot_seir_curves(tmp_path: Path):
    sol = SEIRModel(N=10_000).simulate(days=60)
    df = sol.to_frame(start_date="2020-03-15")
    out = tmp_path / "seir.png"
    plot_seir_curves(df, save_path=out)
    assert out.exists() and out.stat().st_size > 0


def test_plot_scenario_comparison(tmp_path: Path):
    s1 = SEIRModel(N=5_000, beta=0.3).simulate(days=50).to_frame("2020-03-15")
    s2 = SEIRModel(N=5_000, beta=0.5).simulate(days=50).to_frame("2020-03-15")
    out = tmp_path / "scen.png"
    plot_scenario_comparison({"bajo": s1, "alto": s2}, column="I", save_path=out)
    assert out.exists()


def test_plot_network(tmp_path: Path):
    G = nx.barabasi_albert_graph(50, 2, seed=1)
    out = tmp_path / "net.png"
    plot_network(G, save_path=out)
    assert out.exists()


def test_plot_fit_vs_data(tmp_path: Path):
    observed = pd.DataFrame(
        {
            "fecha": pd.date_range("2020-03-15", periods=60),
            "casos_diarios": np.random.default_rng(1).poisson(5, size=60),
        }
    )
    observed["casos_acumulados"] = observed["casos_diarios"].cumsum()
    model_df = SEIRModel(N=10_000).simulate(days=59).to_frame("2020-03-15")
    out = tmp_path / "fit.png"
    plot_fit_vs_data(observed, model_df, save_path=out)
    assert out.exists()
