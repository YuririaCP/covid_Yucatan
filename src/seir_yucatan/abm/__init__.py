"""Modelo basado en agentes (ABM) con Mesa.

El mundo es un grafo dirigido pesado donde cada nodo es un municipio
que contiene una rejilla (MultiGrid) habitada por agentes-individuos
con estados SEIR. Los agentes se mueven en la rejilla y, con probabilidad
proporcional al peso de las aristas salientes y a la movilidad global,
migran entre municipios.
"""

from seir_yucatan.abm.agent import Individual, HealthState
from seir_yucatan.abm.model import EpidemicModel

__all__ = ["Individual", "HealthState", "EpidemicModel"]
