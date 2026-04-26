# SEIR-Yucatán

Sistema de modelación epidemiológica COVID-19 basado en tres enfoques complementarios: **ecuaciones diferenciales ordinarias (EDO)**, **redes complejas** y **modelado basado en agentes (ABM)**. Desarrollado en el marco del proyecto institucional Grupo de Trabajo COVID-19 UNAM-Mérida (IIMAS-UNAM, CIMAT, IBT-UNAM, UADY) como herramienta de análisis y visualización de la dinámica epidémica con datos reales del estado de Yucatán, México.

## Autores

- **J. Rogelio Pérez Buendía** — CONACYT-CIMAT Mérida
- **Yuriria Cortés Poza** — IIMAS-UNAM, Unidad Mérida

## Instalación

```bash
git clone <repo>
cd seir-yucatan
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Uso rápido

```bash
# Módulo EDO: ajuste a datos reales de Yucatán
seir-yucatan run ode --config configs/ode_yucatan.yaml

# Módulo de redes: SEIR sobre red libre de escala
seir-yucatan run network --config configs/network_default.yaml

# Modelo basado en agentes
seir-yucatan run abm --config configs/abm_yucatan.yaml
```

O como API de Python:

```python
from seir_yucatan.ode import SEIRModel
from seir_yucatan.data.loaders import load_yucatan_cases

cases = load_yucatan_cases("data/raw/Casos_Diarios_Yucatan_Confirmados_20230625.csv")
model = SEIRModel(N=2_259_098, beta=0.45, sigma=1/5.2, gamma=1/10)
sol = model.simulate(days=365)
```

## Estructura

```
seir-yucatan/
├── src/seir_yucatan/       # Paquete principal
│   ├── ode/                # Módulo EDO (SciPy)
│   ├── network/            # Módulo redes complejas (NetworkX)
│   ├── abm/                # Módulo agentes (Mesa)
│   ├── data/               # Loaders y generador sintético
│   ├── viz/                # Visualización unificada
│   └── cli/                # Interfaz de línea de comandos
├── tests/                  # Tests pytest
├── notebooks/              # Notebooks reproducibles por módulo
├── configs/                # Configuraciones YAML
├── data/                   # Datos crudos y procesados
├── informe/                # Informe técnico LaTeX
├── manual/                 # Manual de usuario
└── figures/                # Figuras generadas
```

## Reproducibilidad

Todos los experimentos usan semillas explícitas (`seed` en YAML) y versiones fijadas de dependencias. Los notebooks en `notebooks/` reproducen cada figura del informe técnico.

## Tests

```bash
pytest tests/ -v --cov=src/seir_yucatan
```

## Cita

```bibtex
@software{seir_yucatan_2026,
  author  = {P{\'e}rez-Buend{\'i}a, J. Rogelio and Cort{\'e}s-Poza, Yuriria},
  title   = {SEIR-Yucatán: Sistema de modelación epidemiológica COVID-19 basado en EDO, redes complejas y agentes},
  year    = {2026},
  version = {1.0.0}
}
```

## Licencia

MIT © 2020-2026 J. R. Pérez-Buendía, Y. Cortés-Poza.
