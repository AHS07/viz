"""CLI stub."""

import typer

app = typer.Typer()


@app.command()
def run(case_dir: str):
    raise NotImplementedError("CLI not implemented until Phase 5")
