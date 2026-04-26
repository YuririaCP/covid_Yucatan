"""Carga de datos reales de Yucatán en formato canónico.

Loaders esperan fuentes públicas de la Secretaría de Salud de Yucatán
(formato ancho con columnas por fecha), INEGI (poblaciones municipales) y
DIVA-GIS/INEGI (red vial municipal). Todos convierten al formato largo y
tipado definido en `schemas.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import networkx as nx
import numpy as np
import pandas as pd


def load_yucatan_cases(
    path: Union[str, Path],
    cve_ent: str = "31",
) -> pd.DataFrame:
    """Carga casos diarios confirmados de Yucatán en formato canónico.

    El CSV público de la Secretaría de Salud (o Datos Abiertos federales
    reformateados) viene en formato ancho: una fila por estado, columnas
    `cve_ent, poblacion, nombre, DD/MM/AA, DD/MM/AA, ...`.

    Parameters
    ----------
    path : str or Path
        Ruta al CSV fuente.
    cve_ent : str
        Clave del estado a filtrar (por defecto "31" = Yucatán).

    Returns
    -------
    pd.DataFrame
        Columnas: fecha (datetime), casos_diarios (int), casos_acumulados
        (int), poblacion (int), cve_ent (str), nombre (str).
    """
    df_wide = pd.read_csv(path, dtype={"cve_ent": str})
    df_wide["cve_ent"] = df_wide["cve_ent"].astype(str).str.zfill(2)
    df_wide = df_wide[df_wide["cve_ent"] == cve_ent].copy()

    if df_wide.empty:
        raise ValueError(f"No se encontraron datos para cve_ent={cve_ent}")

    meta_cols = ["cve_ent", "poblacion", "nombre"]
    date_cols = [c for c in df_wide.columns if c not in meta_cols]

    row = df_wide.iloc[0]
    fechas = pd.to_datetime(date_cols, format="%d/%m/%y", errors="coerce")
    casos_diarios = pd.Series(row[date_cols].values, index=fechas).astype(int)

    out = pd.DataFrame(
        {
            "fecha": casos_diarios.index,
            "casos_diarios": casos_diarios.values,
            "cve_ent": row["cve_ent"],
            "poblacion": int(row["poblacion"]),
            "nombre": row["nombre"],
        }
    )
    out["casos_acumulados"] = out["casos_diarios"].cumsum()
    out = out.sort_values("fecha").reset_index(drop=True)
    return out


def load_mobility(path: Union[str, Path]) -> pd.DataFrame:
    """Carga el índice de movilidad diario.

    Espera un CSV con columnas `fecha, indice_movilidad` donde
    indice_movilidad ∈ [0, 1.5] (1.0 = baseline pre-pandemia).

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    pd.DataFrame con columnas `fecha`, `indice_movilidad`.
    """
    df = pd.read_csv(path)
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.sort_values("fecha").reset_index(drop=True)
    return df


def load_municipalities(path: Union[str, Path]) -> pd.DataFrame:
    """Carga lista de municipios de Yucatán con población y coordenadas.

    Espera CSV con columnas: cve_mun, nombre, poblacion, latitud, longitud.
    """
    df = pd.read_csv(path, dtype={"cve_mun": str})
    df["cve_mun"] = df["cve_mun"].astype(str).str.zfill(5)
    for col in ("nombre", "poblacion", "latitud", "longitud"):
        if col not in df.columns:
            raise ValueError(f"Columna requerida ausente: {col}")
    return df


def load_road_network(
    path: Union[str, Path],
    municipalities: pd.DataFrame,
) -> nx.DiGraph:
    """Carga la red vial entre municipios como un grafo dirigido pesado.

    CSV esperado con columnas: origen, destino, peso, distancia_km (opcional).
    Los nodos se crean desde `municipalities` para asegurar que todos
    estén presentes aún si algunos son aislados.

    Returns
    -------
    networkx.DiGraph con atributos de nodo (nombre, poblacion, lat, lon) y
    atributos de arista (peso, distancia_km).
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

    edges = pd.read_csv(path, dtype={"origen": str, "destino": str})
    edges["origen"] = edges["origen"].str.zfill(5)
    edges["destino"] = edges["destino"].str.zfill(5)
    for _, e in edges.iterrows():
        G.add_edge(
            e["origen"],
            e["destino"],
            peso=float(e["peso"]),
            distancia_km=float(e.get("distancia_km", np.nan)),
        )
    return G


def mobility_from_cases_heuristic(
    cases: pd.DataFrame,
    window: int = 14,
    min_mobility: float = 0.3,
) -> pd.DataFrame:
    """Estimador heurístico de movilidad a falta de datos de Google/Apple.

    Aproxima la movilidad como el complemento de la intensidad de casos
    suavizada. Útil para bootstrapear el ajuste cuando no hay serie de
    movilidad disponible; debe ser reemplazado por datos reales siempre
    que sea posible. Documentado explícitamente en el informe como proxy.

    Parameters
    ----------
    cases : pd.DataFrame
        Con columnas `fecha`, `casos_diarios`.
    window : int
        Ventana de suavizado (días).
    min_mobility : float
        Cota inferior para evitar colapso numérico.
    """
    s = cases["casos_diarios"].rolling(window, min_periods=1).mean()
    s_norm = s / max(s.max(), 1)
    mob = 1.0 - 0.7 * s_norm
    mob = mob.clip(lower=min_mobility, upper=1.0)
    return pd.DataFrame({"fecha": cases["fecha"], "indice_movilidad": mob.values})
