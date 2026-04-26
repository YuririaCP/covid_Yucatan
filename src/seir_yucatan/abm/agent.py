"""Agente individual del modelo ABM."""

from __future__ import annotations

from enum import IntEnum

from mesa import Agent


class HealthState(IntEnum):
    """Estados compartimentales del agente (SEIR)."""

    SUSCEPTIBLE = 0
    EXPUESTO = 1
    INFECTADO = 2
    RECUPERADO = 3


class Individual(Agent):
    """Agente individual con estado SEIR y ubicación en grafo + rejilla.

    Attributes
    ----------
    state : HealthState
        Estado actual con respecto a la enfermedad.
    municipio : str
        Clave del municipio actual (nodo del grafo).
    days_in_state : int
        Días desde el último cambio de estado.
    incubation_time : int
        Tiempo que permanecerá expuesto antes de volverse infeccioso.
    infectious_time : int
        Tiempo que permanecerá infectado antes de recuperarse.
    """

    def __init__(
        self,
        unique_id: int,
        model,
        municipio: str,
        state: HealthState = HealthState.SUSCEPTIBLE,
    ):
        super().__init__(unique_id, model)
        self.state = state
        self.municipio = municipio
        self.days_in_state = 0
        self.incubation_time = max(int(self.random.gauss(5.2, 1.5)), 1)
        self.infectious_time = max(int(self.random.gauss(10.0, 2.5)), 1)

    def step(self) -> None:
        """Un paso del agente: movimiento local + posible migración + transición."""
        self._move_in_grid()
        if self.random.random() < self.model.migration_prob * self.model.mobility_t:
            self._migrate()
        self._try_infect_neighbors()
        self._advance_state()

    # ---- Movimiento ---------------------------------------------------
    def _move_in_grid(self) -> None:
        grid = self.model.grids[self.municipio]
        pos = grid.get_agent_position(self)
        if pos is None:
            return
        neighborhood = grid.get_neighborhood(pos, moore=True, include_center=False)
        new_pos = self.random.choice(neighborhood)
        grid.move_agent(self, new_pos)

    def _migrate(self) -> None:
        """Migra a un municipio vecino siguiendo los pesos salientes."""
        G = self.model.graph
        if self.municipio not in G:
            return
        out_edges = list(G.out_edges(self.municipio, data=True))
        if not out_edges:
            return
        weights = [max(d.get("peso", 0.0), 0.0) for _, _, d in out_edges]
        total = sum(weights)
        if total <= 0:
            return
        probs = [w / total for w in weights]
        dest = self.random.choices([v for _, v, _ in out_edges], weights=probs, k=1)[0]
        # Remover del grid actual
        grid_from = self.model.grids[self.municipio]
        pos = grid_from.get_agent_position(self)
        if pos is not None:
            grid_from.remove_agent(self)
        # Agregar al grid destino
        grid_to = self.model.grids[dest]
        w, h = grid_to.width, grid_to.height
        new_pos = (self.random.randrange(w), self.random.randrange(h))
        grid_to.place_agent(self, new_pos)
        self.municipio = dest

    # ---- Dinámica de contagio ----------------------------------------
    def _try_infect_neighbors(self) -> None:
        if self.state != HealthState.INFECTADO:
            return
        grid = self.model.grids[self.municipio]
        pos = grid.get_agent_position(self)
        if pos is None:
            return
        neighbors = grid.get_neighbors(pos, moore=True, include_center=True, radius=1)
        for other in neighbors:
            if other is self or other.state != HealthState.SUSCEPTIBLE:
                continue
            if self.random.random() < self.model.beta_contact * self.model.mobility_t:
                other.state = HealthState.EXPUESTO
                other.days_in_state = 0

    def _advance_state(self) -> None:
        self.days_in_state += 1
        if self.state == HealthState.EXPUESTO and self.days_in_state >= self.incubation_time:
            self.state = HealthState.INFECTADO
            self.days_in_state = 0
        elif self.state == HealthState.INFECTADO and self.days_in_state >= self.infectious_time:
            self.state = HealthState.RECUPERADO
            self.days_in_state = 0
