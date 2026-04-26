"""Generadores de datos sintéticos reproducibles.

Útiles para:
- Pruebas unitarias (sin depender de CSVs externos).
- Ejecutar todo el pipeline end-to-end antes de tener datos reales.
- Documentar en el informe cómo reproducir resultados sin acceso directo
  a fuentes oficiales.

Todos los generadores aceptan `seed` para reproducibilidad.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

import networkx as nx
import numpy as np
import pandas as pd


def generate_synthetic_cases(
    n_days: int = 365,
    population: int = 2_259_098,
    start_date: str = "2020-03-15",
    peak_day: int = 120,
    peak_daily: int = 400,
    seed: int = 42,
) -> pd.DataFrame:
    """Genera una serie sintética de casos diarios con forma epidémica.

    Modelo generativo: Gaussiana centrada en `peak_day` con ruido Poisson.

    Returns
    -------
    pd.DataFrame con columnas fecha, casos_diarios, casos_acumulados,
    poblacion, cve_ent, nombre.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    signal = peak_daily * np.exp(-((t - peak_day) ** 2) / (2 * (n_days / 6) ** 2))
    daily = rng.poisson(signal).astype(int)
    start = datetime.fromisoformat(start_date)
    fechas = [start + timedelta(days=int(i)) for i in t]
    df = pd.DataFrame(
        {
            "fecha": fechas,
            "casos_diarios": daily,
            "poblacion": population,
            "cve_ent": "31",
            "nombre": "YUCATAN (sintético)",
        }
    )
    df["casos_acumulados"] = df["casos_diarios"].cumsum()
    return df


def generate_synthetic_mobility(
    n_days: int = 365,
    start_date: str = "2020-03-15",
    lockdown_day: int = 20,
    reopening_day: int = 180,
    min_mobility: float = 0.35,
    seed: int = 42,
) -> pd.DataFrame:
    """Genera un perfil de movilidad sintético tipo 'lockdown y reapertura'.

    Valores ~ 1.0 antes del lockdown, descenso rápido a `min_mobility`,
    recuperación gradual tras `reopening_day`. Ruido gaussiano pequeño.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    mob = np.ones_like(t, dtype=float)
    # Bajada
    mask_lock = (t >= lockdown_day) & (t < reopening_day)
    drop = min_mobility + (1 - min_mobility) * np.exp(-(t[mask_lock] - lockdown_day) / 10)
    mob[mask_lock] = drop
    # Reapertura
    mask_open = t >= reopening_day
    back = min_mobility + (1 - min_mobility) * (
        1 - np.exp(-(t[mask_open] - reopening_day) / 60)
    )
    mob[mask_open] = np.minimum(back, 1.0)
    mob += rng.normal(0, 0.02, size=n_days)
    mob = np.clip(mob, 0.1, 1.1)
    start = datetime.fromisoformat(start_date)
    fechas = [start + timedelta(days=int(i)) for i in t]
    return pd.DataFrame({"fecha": fechas, "indice_movilidad": mob})


def generate_synthetic_municipalities(
    n: int = 20,
    total_population: int = 2_259_098,
    seed: int = 42,
) -> pd.DataFrame:
    """Genera una lista sintética de municipios con coordenadas plausibles
    en el área de Yucatán (bbox aproximado: lat 19-22, lon -91 a -87).

    La distribución de población sigue una ley de Pareto (se parece a la
    realidad de Yucatán donde Mérida concentra la mayor parte).
    """
    rng = np.random.default_rng(seed)
    pops = rng.pareto(1.3, size=n) + 1
    pops = (pops / pops.sum() * total_population).astype(int)
    pops[0] = max(pops[0], int(0.45 * total_population))  # Mérida como cabecera
    pops = np.maximum(pops, 1000)
    pops = (pops / pops.sum() * total_population).astype(int)
    lats = rng.uniform(19.5, 21.6, size=n)
    lons = rng.uniform(-90.4, -87.6, size=n)
    nombres = [f"Municipio_{i:02d}" for i in range(n)]
    nombres[0] = "Merida (sintético)"
    df = pd.DataFrame(
        {
            "cve_mun": [f"31{i:03d}" for i in range(n)],
            "nombre": nombres,
            "poblacion": pops,
            "latitud": lats,
            "longitud": lons,
        }
    )
    return df


def generate_synthetic_road_network(
    municipalities: pd.DataFrame,
    avg_neighbors: int = 4,
    seed: int = 42,
) -> nx.DiGraph:
    """Genera una red vial sintética conectando municipios por proximidad.

    Para cada municipio se conecta a sus `avg_neighbors` vecinos más
    cercanos por distancia geodésica aproximada. Pesos iniciales = 1.0
    (libre tránsito); se modulan después por el factor de movilidad.
    """
    G = nx.DiGraph()
    for _, m in municipalities.iterrows():
        G.add_node(
            m["cve_mun"],
            nombre=m["nombre"],
            poblacion=int(m["poblacion"]),
            latitud=float(m["latitud"]),
            longitud=float(m["longitud"]),
        )
    coords = municipalities[["latitud", "longitud"]].values
    for i, cve_i in enumerate(municipalities["cve_mun"]):
        d = np.sqrt(((coords - coords[i]) ** 2).sum(axis=1))
        nearest = np.argsort(d)[1 : avg_neighbors + 1]
        for j in nearest:
            cve_j = municipalities["cve_mun"].iloc[j]
            G.add_edge(cve_i, cve_j, peso=1.0, distancia_km=float(d[j] * 111))
            G.add_edge(cve_j, cve_i, peso=1.0, distancia_km=float(d[j] * 111))
    return G
