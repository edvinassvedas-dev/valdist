"""valdist CLI — run | solve | validate | worlds | calibrate."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import typer

app = typer.Typer(
    name="valdist",
    help="Probabilistic intrinsic-value engine.",
    add_completion=False,
)


def _checked_sampling(sampling: str) -> Literal["mc", "lhs"]:
    """Validate --sampling once, for every command that runs a model."""
    if sampling not in ("mc", "lhs"):
        typer.echo(f"--sampling must be 'mc' or 'lhs', got {sampling!r}", err=True)
        raise typer.Exit(code=1)
    return sampling  # type: ignore[return-value]


def _checked_price(price: float | None) -> None:
    if price is not None and not (math.isfinite(price) and price > 0):
        typer.echo(f"--price must be positive and finite, got {price}", err=True)
        raise typer.Exit(code=1)


def _schema_error_line(error) -> str:
    where = ".".join(str(part) for part in error["loc"])
    line = f"{where}: {error['msg']}" if where else error["msg"]
    value = error["input"]
    return f"{line}, got {value!r}" if isinstance(value, (str, int, float)) else line


def _load(spec_path: Path):
    """Load a spec, or print why it cannot be loaded and exit 1."""
    import pydantic
    import yaml

    from valdist.spec.loader import load_spec

    try:
        return load_spec(spec_path)
    except pydantic.ValidationError as exc:
        header = f"INVALID – '{spec_path}' has {exc.error_count()} error(s):"
        lines = [_schema_error_line(e) for e in exc.errors()]
    except OSError as exc:
        header = f"Cannot read '{spec_path}':"
        lines = [exc.strerror or str(exc)]
    except (ValueError, yaml.YAMLError) as exc:
        header = f"INVALID – '{spec_path}' could not be loaded:"
        lines = str(exc).splitlines()

    typer.echo(header, err=True)
    for line in lines:
        typer.echo(f"  {line}", err=True)
    raise typer.Exit(code=1)


def _load_and_hydrate(spec_path: Path):
    """Load a spec and build its Model, turning a rejected spec into a clean
    CLI failure (the digest on stderr, exit 1) rather than a raw traceback.
    """
    from valdist.spec.loader import hydrate
    from valdist.spec.validate import SpecError, check_marginal_fit

    model_spec = _load(spec_path)
    try:
        model = hydrate(model_spec)
    except SpecError as exc:
        typer.echo(f"INVALID – '{spec_path}' has {len(exc.errors)} error(s):", err=True)
        for e in exc.errors:
            typer.echo(f"  {e}", err=True)
        raise typer.Exit(code=1) from None

    # Non-fatal quality notices never block the run, but must not be invisible.
    for n in check_marginal_fit(model_spec):
        typer.echo(f"NOTICE – {n}", err=True)

    return model_spec, model


@app.command()
def run(
    spec: Path = typer.Argument(..., help="Path to YAML/JSON spec file."),
    sampling: str = typer.Option(
        "mc", "--sampling", help="'mc' (default) or 'lhs' (Latin Hypercube Sampling)."
    ),
    swings: bool = typer.Option(
        False, "--swings", help="Also print each driver's own effect, others at median."
    ),
    price: float | None = typer.Option(
        None, "--price", help="Run at this price instead of the spec's."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the report as JSON."),
) -> None:
    """Run a valuation spec and print results."""
    from valdist import report

    sampling_literal = _checked_sampling(sampling)
    _checked_price(price)
    if as_json and swings:
        typer.echo("--json and --swings cannot be combined", err=True)
        raise typer.Exit(code=1)
    model_spec, model = _load_and_hydrate(spec)
    result = model.run(
        n=model_spec.n,
        price=model_spec.price if price is None else price,
        seed=model_spec.seed,
        sampling=sampling_literal,
        nu=model_spec.nu,
    )
    typer.echo(report.to_json(result) if as_json else report.to_text(result))
    if swings:
        typer.echo(report.format_swings(model.driver_swings()))


@app.command()
def solve(
    spec: Path = typer.Argument(..., help="Path to YAML/JSON spec file."),
    set_: list[str] = typer.Option(
        [], "--set", help="Hold an input at a value, NAME=VALUE; repeatable."
    ),
    price: float | None = typer.Option(
        None, "--price", help="Solve at this price instead of the spec's."
    ),
) -> None:
    """Value at base (every driver at its p50), and each driver's implied input at the price."""
    from valdist import report
    from valdist.adapters.registry import optional_inputs, required_inputs
    from valdist.core.diagnostics import collect_diagnostics

    overrides: dict[str, float] = {}
    for item in set_:
        name, sep, raw = item.partition("=")
        try:
            overrides[name.strip()] = float(raw)
        except ValueError:
            sep = ""
        if not sep or not name.strip():
            typer.echo(f"--set expects NAME=VALUE, got {item!r}", err=True)
            raise typer.Exit(code=1)

    _checked_price(price)
    model_spec, model = _load_and_hydrate(spec)
    required = required_inputs(model_spec.valuation)
    if required is None:
        known = set(model.names) | set(model.constants)
    else:
        known = set(required) | (optional_inputs(model_spec.valuation) or set())
    unknown = sorted(set(overrides) - known)
    if unknown:
        typer.echo(
            f"--set names no input of '{model_spec.valuation}': {', '.join(unknown)}; "
            f"known: {', '.join(sorted(known))}",
            err=True,
        )
        raise typer.Exit(code=1)
    with collect_diagnostics() as counts:
        value = model.value_at(overrides)
    target = model_spec.price if price is None else price
    implied = None if target is None else model.implied(target, overrides)
    typer.echo(report.format_solve(value, overrides, sorted(counts), target, implied))


@app.command()
def validate(
    spec: Path = typer.Argument(..., help="Path to YAML/JSON spec file."),
) -> None:
    """Validate a spec file and report all errors, plus non-fatal quality notices."""
    from valdist.spec.validate import check_marginal_fit
    from valdist.spec.validate import validate as _validate

    model_spec = _load(spec)
    errors = _validate(model_spec)
    notices = check_marginal_fit(model_spec)

    if not errors:
        typer.echo(f"OK – '{spec}' is valid.")
    else:
        typer.echo(f"INVALID – '{spec}' has {len(errors)} error(s):", err=True)
        for e in errors:
            typer.echo(f"  {e}", err=True)

    if notices:
        typer.echo(f"NOTICE – {len(notices)} non-fatal quality notice(s):")
        for n in notices:
            typer.echo(f"  {n}")

    if errors:
        raise typer.Exit(code=1)


@app.command()
def worlds(
    spec: Path = typer.Argument(..., help="Path to YAML/JSON spec file."),
    sampling: str = typer.Option(
        "mc", "--sampling", help="'mc' (default) or 'lhs' (Latin Hypercube Sampling)."
    ),
) -> None:
    """Extract percentile worlds from a spec run."""
    from valdist import report

    sampling_literal = _checked_sampling(sampling)
    model_spec, model = _load_and_hydrate(spec)
    result = model.run(
        n=model_spec.n,
        price=model_spec.price,
        seed=model_spec.seed,
        sampling=sampling_literal,
        nu=model_spec.nu,
    )
    typer.echo(report.print_worlds(result))


@app.command()
def plot(
    spec: Path = typer.Argument(..., help="Path to YAML/JSON spec file."),
    kind: str = typer.Option("tornado", "--kind", help="'tornado' or 'distribution'."),
    out: Path = typer.Option(..., "--out", help="Output PNG path."),
    theme: str = typer.Option("light", "--theme", help="'light' or 'dark'."),
    sampling: str = typer.Option(
        "mc", "--sampling", help="'mc' (default) or 'lhs' (Latin Hypercube Sampling)."
    ),
) -> None:
    """Render a chart from a spec run (requires `pip install valdist[plot]`)."""
    if kind not in ("tornado", "distribution"):
        typer.echo(f"--kind must be 'tornado' or 'distribution', got {kind!r}", err=True)
        raise typer.Exit(code=1)
    if theme not in ("light", "dark"):
        typer.echo(f"--theme must be 'light' or 'dark', got {theme!r}", err=True)
        raise typer.Exit(code=1)
    # Without this, `valdist plot` after `valdist run --sampling lhs` charted a
    # DIFFERENT set of draws than the report the analyst had just read.
    sampling_literal = _checked_sampling(sampling)

    try:
        from valdist import plot as plot_module
    except ImportError:
        typer.echo(
            "matplotlib is not installed – run `pip install valdist[plot]` to use this command.",
            err=True,
        )
        raise typer.Exit(code=1) from None

    model_spec, model = _load_and_hydrate(spec)
    result = model.run(
        n=model_spec.n,
        price=model_spec.price,
        seed=model_spec.seed,
        sampling=sampling_literal,
        nu=model_spec.nu,
    )

    fig = (
        plot_module.plot_tornado(result, theme=theme)
        if kind == "tornado"
        else plot_module.plot_value_distribution(result, theme=theme)
    )
    try:
        fig.savefig(out, dpi=150)
    finally:
        # matplotlib keeps every un-closed figure alive in its global registry,
        # so a programmatic caller looping over specs leaks one per call.
        import matplotlib.pyplot as plt

        plt.close(fig)
    typer.echo(f"Wrote {out}")


@app.command()
def calibrate(
    folder: Path = typer.Argument(..., help="Folder of (spec, realised) pairs."),
    lo: float = typer.Option(0.10, "--lo", help="Lower quantile of coverage band."),
    hi: float = typer.Option(0.90, "--hi", help="Upper quantile of coverage band."),
    n: int = typer.Option(50_000, "--n", help="MC draws per spec."),
    seed: int = typer.Option(0, "--seed", help="RNG seed per spec."),
    sampling: str = typer.Option(
        "mc", "--sampling", help="'mc' (default) or 'lhs' (Latin Hypercube Sampling)."
    ),
) -> None:
    """Check calibration: fraction of realised outcomes inside the P10-P90 band."""
    from valdist.calibrate.coverage import check_coverage

    sampling_literal = _checked_sampling(sampling)
    result = check_coverage(folder, band=(lo, hi), n=n, seed=seed, sampling=sampling_literal)

    if result.n_pairs == 0 and not result.errors:
        typer.echo("No (spec, realised) pairs found in folder.", err=True)
        raise typer.Exit(code=1)

    if result.n_pairs:
        lo_pct = int(round(lo * 100))
        hi_pct = int(round(hi * 100))
        typer.echo(f"Coverage check – {result.n_pairs} pair(s)")
        typer.echo(f"  Band:          P{lo_pct}–P{hi_pct}")
        typer.echo(f"  Expected rate: {result.expected_rate:.0%}")
        typer.echo(f"  Observed rate: {result.hit_rate:.1%}  ({result.n_hits}/{result.n_pairs})")

    # A partial backtest is still worth printing, but the rate was computed
    # over a subset of the folder - say so loudly rather than letting it read
    # as a clean result over every pair.
    if result.errors:
        typer.echo(
            f"\nSKIPPED – {len(result.errors)} pair(s) could not be scored; "
            "the rate above covers only the rest:",
            err=True,
        )
        for e in result.errors:
            typer.echo(f"  {e}", err=True)
        raise typer.Exit(code=1)
