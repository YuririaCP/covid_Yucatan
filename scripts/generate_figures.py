"""Genera todas las figuras del informe técnico.

Ejecutar desde la raíz del repo:

    python scripts/generate_figures.py

Las figuras se guardan en figures/ en formato PNG y PDF. Todas las
semillas son explícitas para garantizar reproducibilidad.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from seir_yucatan.abm.model import EpidemicModel
from seir_yucatan.data.loaders import load_yucatan_cases, mobility_from_cases_heuristic
from seir_yucatan.data.synthetic import (
    generate_synthetic_municipalities,
    generate_synthetic_road_network,
)
from seir_yucatan.network.model import NetworkSEIRModel
from seir_yucatan.ode.fitting import fit_to_cases
from seir_yucatan.ode.model import SEIRModel
from seir_yucatan.viz.plots import (
    plot_abm_grid,
    plot_fit_vs_data,
    plot_network,
    plot_scenario_comparison,
    plot_seir_curves,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

RAW_CSV = ROOT / "data" / "raw" / "Casos_Diarios_Yucatan_Confirmados_20230625.csv"


def figure_ode_fit_real_data():
    """Fig. 1: Ajuste del modelo EDO a la primera ola de Yucatán (mar-jul 2020)."""
    print("[1/6] EDO fit vs datos reales (primera ola)...")
    df = load_yucatan_cases(RAW_CSV)
    df_wave1 = df[df["fecha"] <= "2020-07-31"].reset_index(drop=True)

    # Nota metodológica: no usamos movilidad al ajustar porque el índice
    # derivado heurísticamente de los casos es circular. Cuando se cuenta
    # con una serie externa (Google/Apple Mobility, DENUE) se pasa como
    # `mobility=...` al fit_to_cases.
    model, fit = fit_to_cases(df_wave1, population=df_wave1["poblacion"].iloc[0])
    # Reconstruir la predicción en escala de casos reportados
    first = int((df_wave1["casos_acumulados"] > 0).idxmax())
    n_days = len(df_wave1) - first
    sol = model.simulate(days=n_days - 1, initial_exposed=fit.initial_exposed)
    start = df_wave1["fecha"].iloc[first]
    modeled = sol.to_frame(start_date=start.strftime("%Y-%m-%d"))
    # Aplicar la tasa de reporte para visualizar contra datos reportados
    modeled["casos_acumulados"] = fit.reporting_rate * (model.N - modeled["S"])
    modeled["nuevos_casos"] = modeled["casos_acumulados"].diff().fillna(0).clip(lower=0)

    out = FIG_DIR / "fig01_edo_ajuste_yucatan.png"
    plot_fit_vs_data(
        df_wave1.iloc[first:],
        modeled,
        title=(
            f"Ajuste EDO a primera ola — Yucatán "
            f"(β={fit.beta:.3f}, ρ={fit.reporting_rate:.3f}, R²={fit.r_squared:.2f})"
        ),
        save_path=out,
    )
    print(
        f"    ✓ {out.name}  β={fit.beta:.3f}  ρ={fit.reporting_rate:.3f}  R²={fit.r_squared:.2f}"
    )
    return fit


def figure_ode_scenarios():
    """Fig. 2: Escenarios contrafactuales de movilidad con el modelo EDO."""
    print("[2/6] Escenarios de movilidad (EDO)...")
    N = 2_259_098
    scenarios = {}
    for label, m_const in [("sin restricción (m=1.0)", 1.0), ("moderada (m=0.6)", 0.6), ("estricta (m=0.3)", 0.3)]:
        model = SEIRModel(N=N, beta=0.45)
        sol = model.simulate(days=300, initial_exposed=10, mobility=np.full(301, m_const))
        scenarios[label] = sol.to_frame("2020-03-15")
    out = FIG_DIR / "fig02_escenarios_movilidad.png"
    plot_scenario_comparison(
        scenarios, column="I", title="Escenarios de movilidad — infectados activos", save_path=out
    )
    print(f"    ✓ {out.name}")


def figure_network_preliminary():
    """Fig. 3: SEIR sobre red libre de escala (réplica de la figura 3 del PDF)."""
    print("[3/6] SEIR en red libre de escala...")
    model = NetworkSEIRModel(n=1800, m=3, beta=0.4, seed=7)
    result = model.simulate(days=60, initial_infected=5)
    df = result.counts.copy()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(result.t, df["S"], label="Susceptibles", color="#1f77b4")
    ax.plot(result.t, df["E"], label="Expuestos", color="#ff7f0e")
    ax.plot(result.t, df["I"], label="Infectados", color="#d62728")
    ax.plot(result.t, df["R"], label="Recuperados", color="#2ca02c")
    ax.plot(result.t, df["casos_acumulados"], label="Acumulado de casos", color="#111", linestyle="--")
    ax.set_xlabel("días")
    ax.set_ylabel("Personas")
    ax.set_title(f"Simulación SEIR en red — n={model.n}, pico día {result.peak_day}, attack={result.attack_rate:.1%}")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    out = FIG_DIR / "fig03_red_seir.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ {out.name}")


def figure_network_graph():
    """Fig. 4: Visualización de la red SEIR con estados coloreados."""
    print("[4/6] Red coloreada por estado SEIR...")
    model = NetworkSEIRModel(n=300, m=3, beta=0.35, seed=11)
    result = model.simulate(days=15, initial_infected=3)
    out = FIG_DIR / "fig04_red_grafica_seir.png"
    plot_network(
        result.graph, state=result.final_states, title="Red libre de escala — estado a los 15 días", save_path=out
    )
    print(f"    ✓ {out.name}")


def figure_abm_grid_and_graph():
    """Fig. 5: Visualización del ambiente ABM (grafo + rejilla)."""
    print("[5/6] ABM: grafo de municipios + rejilla...")
    muni = generate_synthetic_municipalities(n=12, seed=3)
    G = generate_synthetic_road_network(muni, avg_neighbors=3, seed=3)
    model = EpidemicModel(graph=G, population_scale=800, grid_size=15, seed=7, initial_infected=5)
    model.run(days=20)
    # Guardar grafo
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    pos = {n: (G.nodes[n]["longitud"], G.nodes[n]["latitud"]) for n in G.nodes}
    sizes = [G.nodes[n]["poblacion"] ** 0.5 * 0.8 for n in G.nodes]
    nx.draw_networkx_edges(G, pos, alpha=0.4, ax=axs[0])
    nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color="#5dade2", ax=axs[0])
    nx.draw_networkx_labels(G, pos, font_size=7, ax=axs[0])
    axs[0].set_title("(a) Grafo de municipios")
    axs[0].axis("off")

    # Rejilla de Mérida sintética
    hub = max(G.nodes, key=lambda v: G.nodes[v]["poblacion"])
    grid = model.grids[hub]
    color_map = {0: "#cccccc", 1: "#ffd966", 2: "#e74c3c", 3: "#27ae60"}
    for (x, y), agents in grid.iter_cell_list_contents():
        for k, a in enumerate(agents):
            axs[1].plot(x + k * 0.04, y + k * 0.04, "o", color=color_map[int(a.state)], markersize=4, alpha=0.7)
    axs[1].set_xlim(-1, grid.width)
    axs[1].set_ylim(-1, grid.height)
    axs[1].set_aspect("equal")
    axs[1].set_title(f"(b) Rejilla municipal — {G.nodes[hub]['nombre']}")
    axs[1].grid(alpha=0.2)
    out = FIG_DIR / "fig05_abm_ambiente.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ {out.name}")


def figure_abm_mobility_comparison():
    """Fig. 6: ABM con y sin restricción de movilidad."""
    print("[6/6] ABM — comparativo con/sin restricción de movilidad...")
    muni = generate_synthetic_municipalities(n=10, seed=3)
    G = generate_synthetic_road_network(muni, avg_neighbors=3, seed=3)

    m_free = EpidemicModel(
        graph=G, population_scale=1500, grid_size=15, seed=7, initial_infected=5,
        mobility_profile=np.ones(150),
    )
    df_free = m_free.run(days=120)

    mob_restricted = np.concatenate([np.ones(15), np.full(135, 0.25)])
    m_restr = EpidemicModel(
        graph=G, population_scale=1500, grid_size=15, seed=7, initial_infected=5,
        mobility_profile=mob_restricted,
    )
    df_restr = m_restr.run(days=120)

    fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, df, title in [(axs[0], df_free, "(a) Sin restricciones"), (axs[1], df_restr, "(b) Con restricción de movilidad")]:
        ax.plot(df["S"], label="Susceptibles", color="#1f77b4")
        ax.plot(df["E"], label="Expuestos", color="#ff7f0e")
        ax.plot(df["I"], label="Infectados", color="#d62728")
        ax.plot(df["R"], label="Recuperados", color="#2ca02c")
        ax.set_title(title)
        ax.set_xlabel("días")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    axs[0].set_ylabel("Personas")
    out = FIG_DIR / "fig06_abm_movilidad.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ {out.name}")


if __name__ == "__main__":
    fit = figure_ode_fit_real_data()
    figure_ode_scenarios()
    figure_network_preliminary()
    figure_network_graph()
    figure_abm_grid_and_graph()
    figure_abm_mobility_comparison()
    print("\n✓ Todas las figuras generadas en", FIG_DIR)
    print(f"  EDO fit: β={fit.beta:.3f}, E₀={fit.initial_exposed:.1f}, R²={fit.r_squared:.3f}")
