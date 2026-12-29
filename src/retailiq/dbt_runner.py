"""Run the dbt project against Snowflake or the local DuckDB file."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

DBT_DIR = Path(__file__).resolve().parents[2] / "dbt"


def dbt_build(target: str, duckdb_path: str | Path | None = None) -> None:
    """Build every model and run every data test. Raises if any of them fails."""
    if target not in {"local", "snowflake"}:
        raise ValueError(f"Unknown dbt target: {target}")
    env = {**os.environ, "DBT_SEND_ANONYMOUS_USAGE_STATS": "false"}
    if duckdb_path is not None:
        env["RETAILIQ_DUCKDB"] = str(Path(duckdb_path).resolve())
    command = [sys.executable, "-m", "dbt.cli.main", "build", "--target", target,
               "--project-dir", str(DBT_DIR), "--profiles-dir", str(DBT_DIR)]
    if subprocess.run(command, env=env).returncode != 0:
        raise RuntimeError("dbt build failed. The models or tests that failed are listed above.")
