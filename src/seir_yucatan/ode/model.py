"""Modelo SEIR determinista (compartimental, EDO).

Extensión clásica del modelo de Kermack-McKendrick con un compartimento
adicional de Expuestos (E), y opcionalmente Hospitalizados (H) y
Defunciones (D). La tasa de contacto efectiva β(t) puede modularse por
un factor de movilidad externo m(t) ∈ [0, 1]:

    β_ef(t) = β₀ · m(t)

Ecuaciones (SEIHRD):

    dS/dt = -β_ef(t) · S · I / N
    dE/dt = +β_ef(t) · S · I / N - σ · E
    dI/dt = +σ · E - γ · I - η · I
    dH/dt = +η · I - (ρ + μ) · H
    dR/dt = +γ · I + ρ · H
    dD/dt = +μ · H

donde:
    β₀ = tasa de contacto base,
    σ  = 1 / periodo de incubación,
    γ  = 1 / periodo infeccioso (recuperación en casa),
    η  = tasa de hospitalización desde I,
    ρ  = tasa de alta hospitalaria,
    μ  = tasa de defunción hospitalaria.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


@dataclass
class SEIRParameters:
    """Parámetros epidemiológicos del modelo SEIHRD.

    Valores por defecto basados en la literatura COVID-19 (Lauer et al.
    2020, Li et al. 2020) para cepa original. Deben recalibrarse por
    contexto.
    """

    beta: float = 0.45              # Tasa de contacto base
    sigma: float = 1 / 5.2          # 1 / periodo de incubación (~5.2 días)
    gamma: float = 1 / 10.0         # 1 / periodo infeccioso (~10 días)
    eta: float = 0.02               # Tasa hospitalización (I -> H)
    rho: float = 1 / 14.0           # Tasa alta hospitalaria (H -> R)
    mu: float = 0.01                # Tasa defunción hospitalaria (H -> D)

    def __post_init__(self):
        for name in ("beta", "sigma", "gamma", "eta", "rho", "mu"):
            v = getattr(self, name)
            if v < 0:
                raise ValueError(f"Parámetro {name}={v} debe ser no negativo")


@dataclass
class SEIRSolution:
    """Solución de la integración numérica del sistema SEIHRD."""

    t: np.ndarray                # Tiempo (días)
    S: np.ndarray
    E: np.ndarray
    I: np.ndarray
    H: np.ndarray
    R: np.ndarray
    D: np.ndarray
    N: float
    parameters: SEIRParameters

    def to_frame(self, start_date: Optional[str] = None) -> pd.DataFrame:
        """Convierte la solución a un DataFrame con columnas S, E, I, H, R, D."""
        df = pd.DataFrame(
            {
                "t": self.t,
                "S": self.S,
                "E": self.E,
                "I": self.I,
                "H": self.H,
                "R": self.R,
                "D": self.D,
            }
        )
        df["nuevos_casos"] = np.concatenate(
            [[0], np.diff(self.E + self.I + self.H + self.R + self.D)]
        ).clip(min=0)
        df["casos_acumulados"] = self.N - self.S
        if start_date is not None:
            df["fecha"] = pd.to_datetime(start_date) + pd.to_timedelta(self.t, unit="D")
        return df


class SEIRModel:
    """Modelo SEIHRD determinista, integrado con SciPy.

    Parameters
    ----------
    N : float
        Población total (constante: se asume cerrada).
    beta, sigma, gamma, eta, rho, mu : float
        Parámetros del modelo (ver SEIRParameters).

    Examples
    --------
    >>> model = SEIRModel(N=2_259_098, beta=0.45)
    >>> sol = model.simulate(days=200)
    >>> df = sol.to_frame(start_date="2020-03-15")
    """

    def __init__(
        self,
        N: float,
        beta: float = 0.45,
        sigma: float = 1 / 5.2,
        gamma: float = 1 / 10.0,
        eta: float = 0.02,
        rho: float = 1 / 14.0,
        mu: float = 0.01,
    ):
        self.N = float(N)
        self.parameters = SEIRParameters(
            beta=beta, sigma=sigma, gamma=gamma, eta=eta, rho=rho, mu=mu
        )

    def _rhs(
        self,
        t: float,
        y: np.ndarray,
        mobility: Callable[[float], float],
    ) -> np.ndarray:
        S, E, I, H, R, D = y
        p = self.parameters
        beta_ef = p.beta * float(mobility(t))
        force = beta_ef * S * I / self.N
        dS = -force
        dE = force - p.sigma * E
        dI = p.sigma * E - p.gamma * I - p.eta * I
        dH = p.eta * I - (p.rho + p.mu) * H
        dR = p.gamma * I + p.rho * H
        dD = p.mu * H
        return np.array([dS, dE, dI, dH, dR, dD])

    def simulate(
        self,
        days: int = 365,
        initial_exposed: int = 1,
        initial_infected: int = 0,
        mobility: Optional[Callable[[float], float] | pd.Series | np.ndarray] = None,
        t_eval: Optional[np.ndarray] = None,
    ) -> SEIRSolution:
        """Integra el sistema desde condiciones iniciales.

        Parameters
        ----------
        days : int
            Horizonte de simulación.
        initial_exposed, initial_infected : int
            Condiciones iniciales (por defecto 1 expuesto, 0 infectados).
        mobility : callable, Series, array, or None
            Perfil de movilidad m(t) ∈ [0, 1]. Si es None, m(t) ≡ 1
            (no intervención). Si es array/Series, se interpola linealmente.
        t_eval : array, optional
            Tiempos a evaluar. Por defecto: 1 punto por día.
        """
        mob_fn = self._build_mobility(mobility, days)
        if t_eval is None:
            t_eval = np.arange(days + 1)
        S0 = self.N - initial_exposed - initial_infected
        y0 = np.array([S0, initial_exposed, initial_infected, 0.0, 0.0, 0.0])
        sol = solve_ivp(
            fun=lambda t, y: self._rhs(t, y, mob_fn),
            t_span=(0, days),
            y0=y0,
            method="LSODA",
            t_eval=t_eval,
            rtol=1e-6,
            atol=1e-6,
        )
        if not sol.success:
            raise RuntimeError(f"solve_ivp falló: {sol.message}")
        return SEIRSolution(
            t=sol.t,
            S=sol.y[0],
            E=sol.y[1],
            I=sol.y[2],
            H=sol.y[3],
            R=sol.y[4],
            D=sol.y[5],
            N=self.N,
            parameters=self.parameters,
        )

    @staticmethod
    def _build_mobility(mobility, days):
        if mobility is None:
            return lambda t: 1.0
        if callable(mobility):
            return mobility
        arr = np.asarray(mobility, dtype=float)
        if arr.ndim != 1:
            raise ValueError("mobility debe ser 1D")
        t_grid = np.linspace(0, days, len(arr))

        def _interp(t, t_grid=t_grid, arr=arr):
            return float(np.interp(t, t_grid, arr))

        return _interp

    @property
    def R0(self) -> float:
        """Número reproductivo básico R₀ = β / (γ + η)."""
        p = self.parameters
        return p.beta / (p.gamma + p.eta)
