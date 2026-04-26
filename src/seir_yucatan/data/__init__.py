"""Carga de datos reales y generación de datos sintéticos."""

from seir_yucatan.data.loaders import (
    load_yucatan_cases,
    load_mobility,
    load_municipalities,
    load_road_network,
)
from seir_yucatan.data.synthetic import (
    generate_synthetic_cases,
    generate_synthetic_mobility,
    generate_synthetic_municipalities,
    generate_synthetic_road_network,
)
from seir_yucatan.data.schemas import CasesSchema, MobilitySchema, MunicipalitySchema

__all__ = [
    "load_yucatan_cases",
    "load_mobility",
    "load_municipalities",
    "load_road_network",
    "generate_synthetic_cases",
    "generate_synthetic_mobility",
    "generate_synthetic_municipalities",
    "generate_synthetic_road_network",
    "CasesSchema",
    "MobilitySchema",
    "MunicipalitySchema",
]
