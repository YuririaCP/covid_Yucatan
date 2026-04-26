"""CLI de seir-yucatan.

Uso típico:

    seir-yucatan run ode --config configs/ode_yucatan.yaml
    seir-yucatan run network --config configs/network_default.yaml
    seir-yucatan run abm --config configs/abm_yucatan.yaml
    seir-yucatan info
"""

from __future__ import annotations

from pathlib import Path

import click
import pandas as pd
import yaml

from seir_yucatan import __version__
from seir_yucatan.data.loaders import load_yucatan_cases
from seir_yucatan.data.synthetic import (
    generate_synthetic_municipalities,
    generate_synthetic_road_network,
)


@click.group()
@click.version_option(__version__)
def cli():
    """SEIR-Yucatán: modelación epidemiológica con EDO, redes y agentes."""


@cli.command()
def info():
    """Muestra versión, autores y módulos disponibles."""
    click.echo(f"seir-yucatan v{__version__}")
    click.echo("Autores: J. Rogelio Pérez Buendía, Yuriria Cortés Poza")
    click.echo("Módulos: ode, network, abm, data, viz")


@cli.group()
def run():
    """Ejecuta simulaciones de cada módulo."""


@run.command("ode")
@click.option("--config", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", default="results/ode.csv", type=click.Path(dir_okay=False))
def run_ode(config, output):
    """Integra el modelo SEIR por EDO y guarda la salida."""
    from seir_yucatan.ode.model import SEIRModel

    cfg = yaml.safe_load(Path(config).read_text())
    model = SEIRModel(**cfg["model"])
    sol = model.simulate(**cfg.get("simulation", {}))
    df = sol.to_frame(start_date=cfg.get("start_date"))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    click.echo(f"EDO: guardado {len(df)} filas en {output} (R0={model.R0:.2f})")


@run.command("network")
@click.option("--config", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", default="results/network.csv", type=click.Path(dir_okay=False))
def run_network(config, output):
    """Simula SEIR sobre red libre de escala."""
    from seir_yucatan.network.model import NetworkSEIRModel

    cfg = yaml.safe_load(Path(config).read_text())
    model = NetworkSEIRModel(**cfg["model"])
    sim_cfg = cfg.get("simulation", {})
    result = model.simulate(**sim_cfg)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    result.counts.to_csv(output, index_label="dia")
    click.echo(
        f"Red: guardado en {output} | pico día {result.peak_day} | "
        f"attack rate={result.attack_rate:.1%}"
    )


@run.command("abm")
@click.option("--config", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", default="results/abm.csv", type=click.Path(dir_okay=False))
def run_abm(config, output):
    """Simula el modelo basado en agentes."""
    from seir_yucatan.abm.model import EpidemicModel

    cfg = yaml.safe_load(Path(config).read_text())
    # Grafo: sintético a partir de `municipalities_n`
    muni = generate_synthetic_municipalities(
        n=cfg.get("graph", {}).get("n_municipios", 20),
        seed=cfg.get("seed", 42),
    )
    G = generate_synthetic_road_network(
        muni, avg_neighbors=cfg.get("graph", {}).get("avg_neighbors", 4), seed=cfg.get("seed", 42)
    )
    model = EpidemicModel(graph=G, **cfg["model"])
    df = model.run(days=cfg.get("simulation", {}).get("days", 120))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    click.echo(f"ABM: guardado {len(df)} filas en {output}")


if __name__ == "__main__":
    cli()
