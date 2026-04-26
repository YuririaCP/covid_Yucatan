"""SEIR-Yucatán: modelación epidemiológica COVID-19 con tres enfoques.

Este paquete implementa el modelo compartimental SEIR con tres técnicas
complementarias: ecuaciones diferenciales ordinarias (EDO), redes complejas
y modelado basado en agentes (ABM). Desarrollado en 2020 durante la
emergencia sanitaria por COVID-19, aplicado al estado de Yucatán, México.

Módulos
-------
ode      : SEIR determinista con SciPy y ajuste de parámetros.
network  : SEIR estocástico sobre red libre de escala (NetworkX).
abm      : Modelo basado en agentes con Mesa (grafo de municipios + rejilla).
data     : Carga de datos reales y generación de datos sintéticos.
viz      : Visualización unificada de resultados.
cli      : Interfaz de línea de comandos.
"""

__version__ = "1.0.0"
__authors__ = ["J. Rogelio Pérez Buendía", "Yuriria Cortés Poza"]

from seir_yucatan import abm, data, network, ode, viz

__all__ = ["ode", "network", "abm", "data", "viz", "__version__"]
