"""CLI for sim2ml: convert, validate, and profile simulation data."""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np


@click.group()
def main() -> None:
    """sim2ml: Convert simulation data to ML-ready formats."""


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--target",
    type=click.Choice(["fno", "pointcloud"]),
    default="fno",
    help="Target ML format.",
)
@click.option(
    "--resolution",
    "-r",
    type=int,
    multiple=True,
    default=(64,),
    help="Grid resolution per axis (for FNO target).",
)
@click.option("--fields", "-f", multiple=True, help="Fields to include.")
@click.option(
    "--output", "-o", type=click.Path(), required=True, help="Output directory."
)
def convert(
    input_path: str,
    target: str,
    resolution: tuple[int, ...],
    fields: tuple[str, ...],
    output: str,
) -> None:
    """Convert simulation file(s) to ML-ready format."""
    import torch

    from sim2ml.converters.grid import RegularGridConverter
    from sim2ml.converters.pointcloud import PointCloudConverter
    from sim2ml.reader import SimulationReader

    input_path = Path(input_path)
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)

    reader = SimulationReader()
    field_list = list(fields) if fields else None

    if target == "fno":
        res = resolution[0] if len(resolution) == 1 else resolution
        converter = RegularGridConverter(resolution=res)
    else:
        converter = PointCloudConverter()

    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(input_path.glob("*.vtu"))
        if not files:
            raise click.ClickException(f"No VTU files found in {input_path}")

    for f in files:
        click.echo(f"Converting {f.name}...")
        result = reader.read(f)
        converted = converter.convert(result, field_list)

        if target == "fno":
            out = {
                "x": torch.from_numpy(converted.data),
                "mask": torch.from_numpy(converted.mask),
            }
            torch.save(out, output_path / f"{f.stem}.pt")
        else:
            out = {
                "positions": torch.from_numpy(converted.positions),
                "features": torch.from_numpy(converted.features),
            }
            if converted.neighbors is not None:
                out["neighbors"] = torch.from_numpy(converted.neighbors)
            torch.save(out, output_path / f"{f.stem}.pt")

    click.echo(f"Done. {len(files)} file(s) converted to {output_path}")


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option(
    "--report", "-r", type=click.Path(), help="Save report to JSON file."
)
def validate(input_path: str, report: str | None) -> None:
    """Validate simulation file(s)."""
    from sim2ml.reader import SimulationReader
    from sim2ml.validation import Validator

    input_path = Path(input_path)
    reader = SimulationReader()
    validator = Validator()

    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(input_path.glob("*.vtu"))
        if not files:
            raise click.ClickException(f"No VTU files found in {input_path}")

    all_issues = []
    for f in files:
        result = reader.read(f)
        vr = validator.validate(result)
        click.echo(f"{f.name}: {vr.summary()}")
        for issue in vr.issues:
            all_issues.append(
                {
                    "file": f.name,
                    "severity": issue.severity,
                    "check": issue.check,
                    "message": issue.message,
                    "field": issue.field,
                }
            )

    if report:
        report_path = Path(report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(all_issues, indent=2))
        click.echo(f"Report saved to {report_path}")


@main.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("--fields", "-f", multiple=True, help="Fields to profile.")
@click.option(
    "--output", "-o", type=click.Path(), help="Save stats to JSON file."
)
def profile(input_path: str, fields: tuple[str, ...], output: str | None) -> None:
    """Profile a collection of simulation files."""
    from sim2ml.reader import SimulationReader

    input_path = Path(input_path)
    reader = SimulationReader()

    if input_path.is_file():
        files = [input_path]
    else:
        files = sorted(input_path.glob("*.vtu"))
        if not files:
            raise click.ClickException(f"No VTU files found in {input_path}")

    field_list = list(fields) if fields else None
    stats: dict[str, dict] = {}

    for f in files:
        result = reader.read(f)
        target_fields = field_list or list(result.point_fields.keys())
        for name in target_fields:
            if name not in result.point_fields:
                continue
            data = result.point_fields[name]
            if name not in stats:
                stats[name] = {"min": [], "max": [], "mean": [], "std": []}
            stats[name]["min"].append(float(np.min(data)))
            stats[name]["max"].append(float(np.max(data)))
            stats[name]["mean"].append(float(np.mean(data)))
            stats[name]["std"].append(float(np.std(data)))

    summary = {}
    for name, s in stats.items():
        summary[name] = {
            "min": float(np.min(s["min"])),
            "max": float(np.max(s["max"])),
            "mean": float(np.mean(s["mean"])),
            "std_range": [float(np.min(s["std"])), float(np.max(s["std"]))],
            "num_files": len(s["min"]),
        }
        click.echo(
            f"{name}: min={summary[name]['min']:.4g}, "
            f"max={summary[name]['max']:.4g}, "
            f"mean={summary[name]['mean']:.4g}, "
            f"files={summary[name]['num_files']}"
        )

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2))
        click.echo(f"Stats saved to {out_path}")
