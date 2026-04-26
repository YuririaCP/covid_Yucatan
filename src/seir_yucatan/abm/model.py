"""Modelo global basado en agentes.

Mundo = grafo dirigido pesado G=(V,E), donde V son municipios y E aristas
ponderadas por intensidad de flujo. Cada nodo v ∈ V contiene una
rejilla (SimpleMultiGrid) con agentes-individuos, y los agentes migran
entre municipios siguiendo las probabilidades derivadas de los pesos.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
from mesa import Model
from mesa.datacollection import DataCollector

# El scheduler RandomActivation sigue existiendo en mesa 2.x; en 3.x
# el patrón recomendado es `model.agents.shuffle_do("step")`. Intentamos
# ambos para robustez.
try:
    from mesa.time import RandomActivation  # Mesa 2.x
    _MESA_V = 2
except ImportError:  # pragma: no cover
    RandomActivation = None
    _MESA_V = 3

from seir_yucatan.abm.agent import HealthState, Individual
from seir_yucatan.abm.grid import SimpleMultiGrid


class EpidemicModel(Model):
    """Modelo ABM de una epidemia SEIR sobre un grafo de municipios.

    Parameters
    ----------
    graph : nx.DiGraph
        Grafo dirigido con nodos = municipios y aristas pesadas. Cada
        nodo debe tener atributo `poblacion`.
    agents_per_municipio : int or None
        Si es int, ese número exacto de agentes por municipio. Si es None,
        se toma como `population_scale * poblacion / total_pop`.
    population_scale : int
        Escala total de agentes a simular (útil para bajar de 2.2M a
        decenas de miles).
    grid_size : int
        Lado de la rejilla cuadrada por municipio.
    beta_contact : float
        Probabilidad de infección por contacto por paso.
    sigma, gamma : float
        (Informativo; los tiempos E→I e I→R se toman de los agentes).
    migration_prob : float
        Probabilidad base de intentar migrar en cada paso.
    initial_infected_per_municipio : int
        Infectados iniciales colocados en el municipio con más población.
    mobility_profile : np.ndarray, optional
        Perfil diario de movilidad (0–1). Si es None, constante a 1.
    seed : int
    """

    def __init__(
        self,
        graph: nx.DiGraph,
        agents_per_municipio: Optional[int] = None,
        population_scale: int = 5000,
        grid_size: int = 20,
        beta_contact: float = 0.18,
        sigma: float = 1 / 5.2,
        gamma: float = 1 / 10.0,
        migration_prob: float = 0.02,
        initial_infected: int = 5,
        mobility_profile: Optional[np.ndarray] = None,
        seed: int = 42,
    ):
        super().__init__()
        self.random.seed(seed)
        np.random.seed(seed)
        self.graph = graph
        self.beta_contact = beta_contact
        self.sigma = sigma
        self.gamma = gamma
        self.migration_prob = migration_prob
        self.mobility_profile = (
            np.asarray(mobility_profile, dtype=float) if mobility_profile is not None else None
        )
        self.mobility_t = 1.0
        self.day = 0

        # Asignar número de agentes por municipio
        total_pop = sum(graph.nodes[v]["poblacion"] for v in graph.nodes)
        self.grids: Dict[str, SimpleMultiGrid] = {}
        self.node_agents: Dict[str, List[Individual]] = {node: [] for node in graph.nodes}

        if RandomActivation is not None:
            self.schedule = RandomActivation(self)

        uid = 0
        for node in graph.nodes:
            if agents_per_municipio is not None:
                n_agents = int(agents_per_municipio)
            else:
                frac = graph.nodes[node]["poblacion"] / total_pop
                n_agents = max(int(population_scale * frac), 1)
            self.grids[node] = SimpleMultiGrid(grid_size, grid_size, torus=True)
            for _ in range(n_agents):
                a = Individual(uid, self, node, HealthState.SUSCEPTIBLE)
                self.grids[node].place_agent(
                    a,
                    (self.random.randrange(grid_size), self.random.randrange(grid_size)),
                )
                self.node_agents[node].append(a)
                if _MESA_V == 2:
                    self.schedule.add(a)
                uid += 1

        # Semilla inicial de infectados en el municipio con mayor población
        hub = max(graph.nodes, key=lambda v: graph.nodes[v]["poblacion"])
        seeds = self.random.sample(self.node_agents[hub], k=min(initial_infected, len(self.node_agents[hub])))
        for a in seeds:
            a.state = HealthState.INFECTADO
            a.days_in_state = 0

        # DataCollector
        self.datacollector = DataCollector(
            model_reporters={
                "S": lambda m: m._count(HealthState.SUSCEPTIBLE),
                "E": lambda m: m._count(HealthState.EXPUESTO),
                "I": lambda m: m._count(HealthState.INFECTADO),
                "R": lambda m: m._count(HealthState.RECUPERADO),
                "dia": lambda m: m.day,
                "mobility": lambda m: m.mobility_t,
            }
        )

    def _count(self, state: HealthState) -> int:
        return sum(1 for lst in self.node_agents.values() for a in lst if a.state == state)

    @property
    def all_agents(self) -> List[Individual]:
        out = []
        for lst in self.node_agents.values():
            out.extend(lst)
        return out

    def step(self) -> None:
        if self.mobility_profile is not None and self.day < len(self.mobility_profile):
            self.mobility_t = float(self.mobility_profile[self.day])
        else:
            self.mobility_t = 1.0
        if _MESA_V == 2:
            self.schedule.step()
        else:
            # Mesa 3.x
            self.agents.shuffle_do("step")
        self.datacollector.collect(self)
        self.day += 1

    def run(self, days: int = 120) -> pd.DataFrame:
        """Ejecuta `days` pasos y devuelve el DataFrame del DataCollector."""
        for _ in range(days):
            self.step()
        df = self.datacollector.get_model_vars_dataframe().reset_index(drop=True)
        df["nuevos_casos"] = df["E"].diff().clip(lower=0).fillna(0).astype(int)
        df["casos_acumulados"] = (df["E"] + df["I"] + df["R"]).astype(int)
        return df
