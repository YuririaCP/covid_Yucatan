"""Rejilla municipal simple (evita la dependencia con la API de Mesa MultiGrid,
que cambia entre versiones). Cada celda es una lista de agentes.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple


class SimpleMultiGrid:
    """Rejilla rectangular multiagente de baja complejidad, al estilo de
    mesa.space.MultiGrid pero autocontenida para estabilidad entre
    versiones de Mesa.
    """

    def __init__(self, width: int, height: int, torus: bool = True):
        self.width = int(width)
        self.height = int(height)
        self.torus = torus
        self._cells: Dict[Tuple[int, int], List] = {}
        self._positions: Dict[int, Tuple[int, int]] = {}

    def place_agent(self, agent, pos: Tuple[int, int]) -> None:
        pos = self._wrap(pos)
        self._cells.setdefault(pos, []).append(agent)
        self._positions[id(agent)] = pos

    def remove_agent(self, agent) -> None:
        pos = self._positions.pop(id(agent), None)
        if pos is not None and pos in self._cells:
            try:
                self._cells[pos].remove(agent)
            except ValueError:
                pass

    def move_agent(self, agent, new_pos: Tuple[int, int]) -> None:
        new_pos = self._wrap(new_pos)
        pos = self._positions.get(id(agent))
        if pos == new_pos:
            return
        if pos is not None and pos in self._cells:
            try:
                self._cells[pos].remove(agent)
            except ValueError:
                pass
        self._cells.setdefault(new_pos, []).append(agent)
        self._positions[id(agent)] = new_pos

    def get_agent_position(self, agent) -> Optional[Tuple[int, int]]:
        return self._positions.get(id(agent))

    def get_neighborhood(
        self, pos: Tuple[int, int], moore: bool = True, include_center: bool = False, radius: int = 1
    ) -> List[Tuple[int, int]]:
        x0, y0 = pos
        out = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if not moore and abs(dx) + abs(dy) > radius:
                    continue
                if dx == 0 and dy == 0 and not include_center:
                    continue
                out.append(self._wrap((x0 + dx, y0 + dy)))
        return out

    def get_neighbors(
        self, pos: Tuple[int, int], moore: bool = True, include_center: bool = False, radius: int = 1
    ) -> List:
        result = []
        for p in self.get_neighborhood(pos, moore, include_center, radius):
            result.extend(self._cells.get(p, []))
        return result

    def _wrap(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        x, y = pos
        if self.torus:
            return (x % self.width, y % self.height)
        return (max(0, min(self.width - 1, x)), max(0, min(self.height - 1, y)))

    def iter_cell_list_contents(self):
        for pos, agents in self._cells.items():
            if agents:
                yield pos, list(agents)
