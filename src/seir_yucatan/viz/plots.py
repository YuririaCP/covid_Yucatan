"""Funciones de plotting consistentes entre los tres módulos."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Union

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

_COLORS = {
    "S": "#1f77b4",
    "E": "#ff7f0e",
    "I": "#d62728",
    "H": "#9467bd",
    "R": "#2ca02c",
    "D": "#111111",
}


def _save_or_show(fig, save_path: Optional[Union[str, Path]], dpi: int = 150):
    if save_path is None:
        return fig
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_seir_curves(
    df: pd.DataFrame,
    title: str = "Curvas SEIR",
    columns: Iterable[str] = ("S", "E", "I", "R"),
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot de las curvas compartimentales S, E, I, (H, R, D)."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for c in columns:
        if c in df.columns:
            ax.plot(df.index if "fecha" not in df.columns else df["fecha"], df[c], label=c, color=_COLORS.get(c))
    ax.set_xlabel("Día")
    ax.set_ylabel("Individuos")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    return _save_or_show(fig, save_path)


def plot_fit_vs_data(
    observed: pd.DataFrame,
    modeled: pd.DataFrame,
    col_obs: str = "casos_acumulados",
    col_mod: str = "casos_acumulados",
    title: str = "Ajuste EDO vs datos reales — Yucatán",
    save_path: Optional[Union[str, Path]] = None,
):
    """Compara casos observados (barras) con la curva del modelo."""
    fig, ax = plt.subplots(figsize=(10, 5))
    if "fecha" in observed.columns:
        ax.bar(observed["fecha"], observed["casos_diarios"], alpha=0.45, color="#5dade2", label="Casos diarios (observados)")
    ax.plot(
        modeled["fecha"] if "fecha" in modeled.columns else modeled.index,
        modeled[col_mod],
        color="#c0392b",
        linewidth=2,
        label=f"Modelo ({col_mod})",
    )
    if col_obs in observed.columns:
        ax.plot(
            observed["fecha"] if "fecha" in observed.columns else observed.index,
            observed[col_obs],
            color="#2c3e50",
            linewidth=1.5,
            linestyle="--",
            label=f"Observado ({col_obs})",
        )
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Casos")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    return _save_or_show(fig, save_path)


def plot_scenario_comparison(
    scenarios: Dict[str, pd.DataFrame],
    column: str = "I",
    title: str = "Comparación de escenarios",
    save_path: Optional[Union[str, Path]] = None,
):
    """Superpone la curva `column` para varios escenarios."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, df in scenarios.items():
        x = df["fecha"] if "fecha" in df.columns else df.index
        ax.plot(x, df[column], linewidth=2, label=name)
    ax.set_xlabel("Fecha" if any("fecha" in d.columns for d in scenarios.values()) else "Día")
    ax.set_ylabel(column)
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    return _save_or_show(fig, save_path)


def plot_network(
    G: nx.Graph,
    state: Optional[np.ndarray] = None,
    title: str = "Red de contactos",
    layout: str = "spring",
    save_path: Optional[Union[str, Path]] = None,
):
    """Visualiza la red coloreando nodos por estado SEIR si se da."""
    fig, ax = plt.subplots(figsize=(8, 8))
    if layout == "spring":
        pos = nx.spring_layout(G, seed=42, k=1.0 / np.sqrt(max(G.number_of_nodes(), 1)))
    elif layout == "geo" and all("latitud" in G.nodes[n] for n in G.nodes):
        pos = {n: (G.nodes[n]["longitud"], G.nodes[n]["latitud"]) for n in G.nodes}
    else:
        pos = nx.kamada_kawai_layout(G)
    if state is not None:
        color_map = {0: "#cccccc", 1: "#ffd966", 2: "#e74c3c", 3: "#27ae60"}
        colors = [color_map.get(int(s), "#999") for s in state]
    else:
        colors = "#5dade2"
    nx.draw_networkx_edges(G, pos, alpha=0.25, ax=ax, width=0.6)
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=30, ax=ax, linewidths=0)
    ax.set_title(title)
    ax.axis("off")
    return _save_or_show(fig, save_path)


def plot_abm_grid(
    model,
    municipio: Optional[str] = None,
    title: str = "Rejilla ABM — estado actual",
    save_path: Optional[Union[str, Path]] = None,
):
    """Snapshot de la rejilla de un municipio (el más grande por defecto)."""
    if municipio is None:
        municipio = max(model.graph.nodes, key=lambda v: model.graph.nodes[v]["poblacion"])
    grid = model.grids[municipio]
    color_map = {0: "#cccccc", 1: "#ffd966", 2: "#e74c3c", 3: "#27ae60"}
    fig, ax = plt.subplots(figsize=(7, 7))
    for (x, y), agents in grid.iter_cell_list_contents():
        for k, a in enumerate(agents):
            ax.plot(x + k * 0.04, y + k * 0.04, "o", color=color_map[int(a.state)], markersize=5, alpha=0.7)
    ax.set_xlim(-1, grid.width)
    ax.set_ylim(-1, grid.height)
    ax.set_aspect("equal")
    ax.set_title(f"{title} — {municipio}")
    ax.grid(alpha=0.2)
    return _save_or_show(fig, save_path)
