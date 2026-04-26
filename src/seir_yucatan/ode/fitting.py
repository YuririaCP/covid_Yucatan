"""Ajuste de parámetros del modelo EDO a datos reales.

Estrategia: mínimos cuadrados no lineales sobre casos acumulados
modelados vs observados, usando `scipy.optimize.least_squares`. Se fija
σ y γ a valores de literatura (incubación 5.2 días, infeccioso 10 días)
y se ajustan β y (opcionalmente) el desplazamiento temporal y el número
inicial de expuestos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from seir_yucatan.ode.model import SEIRModel, SEIRParameters


@dataclass
class FitResult:
    """Resultado del ajuste: parámetros óptimos y métricas de calidad.

    Attributes
    ----------
    beta : float
        Tasa de contacto ajustada.
    initial_exposed : float
        Expuestos iniciales.
    reporting_rate : float
        Factor de subregistro ρ ∈ (0, 1] tal que
        casos_reportados ≈ ρ · (N − S(t)). Estándar en la literatura
        epidemiológica de COVID-19 donde solo una fracción de las
        infecciones reales llegan al sistema de vigilancia.
    rmse : float
        Error cuadrático medio en casos observados.
    r_squared : float
        Coeficiente de determinación en la escala de casos reportados.
    """

    beta: float
    initial_exposed: float
    reporting_rate: float
    rmse: float
    r_squared: float
    residuals: np.ndarray
    success: bool
    message: str


def fit_to_cases(
    observed_cases: pd.DataFrame,
    population: float,
    mobility: Optional[pd.Series] = None,
    sigma: float = 1 / 5.2,
    gamma: float = 1 / 10.0,
    beta_bounds: Tuple[float, float] = (0.05, 1.5),
    exposed0_bounds: Tuple[float, float] = (1.0, 5_000.0),
    reporting_bounds: Tuple[float, float] = (0.005, 0.5),
    beta_init: float = 0.4,
    exposed0_init: float = 10.0,
    reporting_init: float = 0.05,
    fit_reporting: bool = True,
) -> Tuple[SEIRModel, FitResult]:
    """Ajusta β y exposed₀ a la serie de casos acumulados observados.

    Parameters
    ----------
    observed_cases : pd.DataFrame
        Columnas `fecha`, `casos_acumulados` (si no existe, se calcula
        desde `casos_diarios`). Se recorta desde el primer día con ≥1 caso.
    population : float
        Tamaño de la población.
    mobility : pd.Series, optional
        Serie alineada al DataFrame de casos con el índice de movilidad.
        Si es None, m(t) ≡ 1.
    sigma, gamma : float
        Parámetros fijos de literatura.
    beta_bounds, exposed0_bounds : (float, float)
        Cotas para el optimizador.
    beta_init, exposed0_init : float
        Valores iniciales.

    Returns
    -------
    (SEIRModel, FitResult)
        Modelo calibrado y resumen del ajuste.
    """
    cases = observed_cases.copy().sort_values("fecha").reset_index(drop=True)
    if "casos_acumulados" not in cases.columns:
        cases["casos_acumulados"] = cases["casos_diarios"].cumsum()

    # Recortar al primer caso
    first = int((cases["casos_acumulados"] > 0).idxmax())
    cases = cases.iloc[first:].reset_index(drop=True)
    days = len(cases)
    y_obs = cases["casos_acumulados"].values.astype(float)

    mob_arr = None
    if mobility is not None:
        mob_arr = np.asarray(mobility.values, dtype=float)[first : first + days]

    scale = max(y_obs.max(), 1.0)

    def residuals(theta):
        if fit_reporting:
            beta, e0, rho = theta
        else:
            beta, e0 = theta
            rho = reporting_init
        model = SEIRModel(N=population, beta=beta, sigma=sigma, gamma=gamma)
        sol = model.simulate(
            days=days - 1,
            initial_exposed=max(e0, 1e-6),
            initial_infected=0,
            mobility=mob_arr,
        )
        # Casos reportados ≈ ρ · (N − S(t))
        y_model = rho * (sol.N - sol.S)
        return (y_model - y_obs) / scale

    if fit_reporting:
        x0 = [beta_init, exposed0_init, reporting_init]
        lb = [beta_bounds[0], exposed0_bounds[0], reporting_bounds[0]]
        ub = [beta_bounds[1], exposed0_bounds[1], reporting_bounds[1]]
    else:
        x0 = [beta_init, exposed0_init]
        lb = [beta_bounds[0], exposed0_bounds[0]]
        ub = [beta_bounds[1], exposed0_bounds[1]]

    res = least_squares(residuals, x0=x0, bounds=(lb, ub), method="trf", max_nfev=400)
    if fit_reporting:
        beta_hat, e0_hat, rho_hat = res.x
    else:
        beta_hat, e0_hat = res.x
        rho_hat = reporting_init
    model = SEIRModel(N=population, beta=beta_hat, sigma=sigma, gamma=gamma)

    # Recalcular predicciones para métricas en escala original
    sol = model.simulate(
        days=days - 1, initial_exposed=max(e0_hat, 1e-6), initial_infected=0, mobility=mob_arr
    )
    y_pred = rho_hat * (sol.N - sol.S)
    rmse = float(np.sqrt(np.mean((y_pred - y_obs) ** 2)))
    ss_res = float(np.sum((y_pred - y_obs) ** 2))
    ss_tot = float(np.sum((y_obs - y_obs.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return model, FitResult(
        beta=beta_hat,
        initial_exposed=e0_hat,
        reporting_rate=rho_hat,
        rmse=rmse,
        r_squared=r2,
        residuals=res.fun,
        success=bool(res.success),
        message=str(res.message),
    )


def compute_r0(params: SEIRParameters) -> float:
    """R₀ = β / (γ + η) para el modelo SEIHRD."""
    return params.beta / (params.gamma + params.eta)
