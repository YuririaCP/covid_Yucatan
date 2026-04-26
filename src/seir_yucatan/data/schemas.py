"""Esquemas de datos (Pydantic) para validar entradas del sistema.

Estos esquemas documentan y validan la forma canónica que esperan los
módulos del paquete. Cualquier fuente de datos (Secretaría de Salud de
Yucatán, Datos Abiertos DGE, INEGI, etc.) debe ser transformada a estos
esquemas por los loaders en `loaders.py`.
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class CasesSchema(BaseModel):
    """Serie temporal de casos confirmados diarios.

    Attributes
    ----------
    fecha : date
        Fecha de reporte.
    casos_diarios : int
        Número de casos nuevos reportados en la fecha (no acumulado).
    poblacion : int
        Población total de la unidad geográfica reportada.
    cve_ent : str
        Clave del estado (31 = Yucatán).
    nombre : str
        Nombre legible de la unidad (ej. "YUCATAN").
    """

    fecha: date
    casos_diarios: int = Field(ge=0)
    poblacion: int = Field(gt=0)
    cve_ent: str
    nombre: str

    @field_validator("cve_ent")
    @classmethod
    def validar_cve(cls, v: str) -> str:
        return str(v).zfill(2)


class MobilitySchema(BaseModel):
    """Índice de reducción de movilidad diario, normalizado a [0, 1].

    Convención: 1.0 = movilidad pre-pandemia (baseline), 0.0 = cero movilidad
    (confinamiento total). Valores intermedios representan reducciones.
    """

    fecha: date
    indice_movilidad: float = Field(ge=0.0, le=1.5)


class MunicipalitySchema(BaseModel):
    """Municipio con atributos necesarios para el modelo ABM."""

    cve_mun: str
    nombre: str
    poblacion: int = Field(gt=0)
    latitud: float
    longitud: float

    @field_validator("cve_mun")
    @classmethod
    def validar_cve(cls, v: str) -> str:
        return str(v).zfill(5)


class RoadEdgeSchema(BaseModel):
    """Arista de la red vial entre municipios.

    El peso normalizado en [0, 1] representa la intensidad del flujo
    de individuos permitido (1 = libre, 0 = bloqueado).
    """

    origen: str
    destino: str
    peso: float = Field(ge=0.0, le=1.0)
    distancia_km: Optional[float] = Field(default=None, ge=0.0)
