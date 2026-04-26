"""SEIR estocástico sobre una red libre de escala (Barabási-Albert).

Cada nodo representa un individuo y cada arista un contacto ponderado en
[0, 1] (1 = contacto estrecho, 0 = sin contacto). En cada paso temporal,
un nodo susceptible se infecta por un vecino infectado con probabilidad

    p_infeccion(i <- j) = 1 - exp(-β · w_ij · m(t))

donde w_ij es el peso normalizado de la arista y m(t) el factor de
movilidad. El periodo latente y el periodo infeccioso se muestrean
de distribuciones exponenciales con medias 1/σ y 1/γ, respectivamente.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import networkx as nx
import numpy as np
import pandas as pd


class State(IntEnum):
    """Estados SEIR como enteros para eficiencia en NumPy."""

    S = 0
    E = 1
    I = 2
    R = 3


@dataclass
class NetworkSEIRResult:
    """Resultado de una corrida estocástica del modelo en red."""

    t: np.ndarray                    # Días simulados
    counts: pd.DataFrame             # Columnas S, E, I, R, nuevos_casos
    final_states: np.ndarray         # Estado final de cada nodo
    graph: nx.Graph
    seed: int

    @property
    def peak_day(self) -> int:
        return int(self.counts["I"].idxmax())

    @property
    def attack_rate(self) -> float:
        n = len(self.final_states)
        return float((self.final_states == State.R).sum() / n)


class NetworkSEIRModel:
    """SEIR sobre red libre de escala (BA) con aristas pesadas y movilidad.

    Parameters
    ----------
    n : int
        Número de nodos (individuos).
    m : int
        Parámetro del modelo Barabási-Albert (aristas nuevas por nodo).
    beta : float
        Tasa de transmisión por contacto unitario (arista con peso 1).
    sigma : float
        1 / periodo de incubación (días).
    gamma : float
        1 / periodo infeccioso (días).
    seed : int
        Semilla para reproducibilidad.
    graph : nx.Graph, optional
        Si se pasa, se usa en lugar de generar uno nuevo. Debe ser no
        dirigido, con atributo `weight` en cada arista.
    """

    def __init__(
        self,
        n: int = 2000,
        m: int = 3,
        beta: float = 0.35,
        sigma: float = 1 / 5.2,
        gamma: float = 1 / 10.0,
        seed: int = 42,
        graph: Optional[nx.Graph] = None,
    ):
        self.n = int(n)
        self.m = int(m)
        self.beta = float(beta)
        self.sigma = float(sigma)
        self.gamma = float(gamma)
        self.seed = int(seed)
        self._rng = np.random.default_rng(seed)
        if graph is None:
            self.graph = self._build_graph()
        else:
            self.graph = graph
            self.n = self.graph.number_of_nodes()
        # Relabel a enteros 0..n-1 para indexado NumPy
        self.graph = nx.convert_node_labels_to_integers(self.graph, label_attribute="orig")
        self._adj = [list(self.graph.neighbors(v)) for v in range(self.n)]
        self._weights = [
            np.array([self.graph[u][v].get("weight", 1.0) for v in self._adj[u]])
            for u in range(self.n)
        ]

    def _build_graph(self) -> nx.Graph:
        """Genera una red libre de escala con pesos uniformes aleatorios."""
        G = nx.barabasi_albert_graph(self.n, self.m, seed=self.seed)
        for u, v in G.edges:
            G[u][v]["weight"] = float(self._rng.uniform(0.3, 1.0))
        return G

    def simulate(
        self,
        days: int = 200,
        initial_infected: int = 5,
        mobility: Optional[np.ndarray] = None,
    ) -> NetworkSEIRResult:
        """Ejecuta la simulación estocástica día a día.

        Parameters
        ----------
        days : int
            Número de pasos (días).
        initial_infected : int
            Nodos infectados iniciales (elegidos uniformemente al azar).
        mobility : array, optional
            Perfil diario de movilidad m(t) ∈ [0, 1]. Si es None, m ≡ 1.

        Returns
        -------
        NetworkSEIRResult
        """
        if mobility is None:
            mobility = np.ones(days + 1)
        else:
            mobility = np.asarray(mobility, dtype=float)
            if len(mobility) < days + 1:
                mobility = np.concatenate([mobility, np.full(days + 1 - len(mobility), mobility[-1])])

        state = np.full(self.n, State.S, dtype=np.int8)
        initial = self._rng.choice(self.n, size=initial_infected, replace=False)
        state[initial] = State.I

        counts_rows = []
        new_cases_rows = []
        for day in range(days + 1):
            mob = float(mobility[day])
            # Contar
            s = int((state == State.S).sum())
            e = int((state == State.E).sum())
            i = int((state == State.I).sum())
            r = int((state == State.R).sum())
            counts_rows.append((s, e, i, r))

            # Transición S -> E (vía vecinos infectados)
            new_exposed = []
            if i > 0 and s > 0:
                infected_nodes = np.where(state == State.I)[0]
                # Para cada infectado, intentar contagiar vecinos susceptibles
                for u in infected_nodes:
                    neighbors = self._adj[u]
                    if not neighbors:
                        continue
                    w = self._weights[u]
                    n_idx = np.asarray(neighbors)
                    sus_mask = state[n_idx] == State.S
                    if not sus_mask.any():
                        continue
                    p = 1.0 - np.exp(-self.beta * w[sus_mask] * mob)
                    r_rand = self._rng.random(size=sus_mask.sum())
                    hit = n_idx[sus_mask][r_rand < p]
                    new_exposed.extend(hit.tolist())
            new_exposed = np.unique(new_exposed) if new_exposed else np.array([], dtype=int)
            new_cases_rows.append(int(len(new_exposed)))

            # Transición E -> I (probabilidad σ)
            e_nodes = np.where(state == State.E)[0]
            if len(e_nodes) > 0:
                to_i = e_nodes[self._rng.random(len(e_nodes)) < self.sigma]
                state[to_i] = State.I

            # Transición I -> R (probabilidad γ)
            i_nodes = np.where(state == State.I)[0]
            if len(i_nodes) > 0:
                to_r = i_nodes[self._rng.random(len(i_nodes)) < self.gamma]
                state[to_r] = State.R

            # Aplicar nuevos expuestos al final del paso
            if len(new_exposed) > 0:
                state[new_exposed] = State.E

        counts = pd.DataFrame(counts_rows, columns=["S", "E", "I", "R"])
        counts["nuevos_casos"] = new_cases_rows
        counts["casos_acumulados"] = counts["nuevos_casos"].cumsum()
        t = np.arange(len(counts))
        return NetworkSEIRResult(
            t=t, counts=counts, final_states=state, graph=self.graph, seed=self.seed
        )
