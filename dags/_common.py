"""Shared settings for the lbviral DAGs (leading underscore: not parsed as a DAG).

Design notes (course Weeks 3-4):
- Every step is a full refresh over a fixed dump, so the DAGs are idempotent and
  ``catchup=False``: there is no per-``logical_date`` slice to backfill. Rerunning a
  failed DAG run (or ``airflow dags test <dag_id>``) rebuilds the same outputs.
- Spark jobs run through ``BashOperator`` as separate processes (one JVM per step,
  memory freed between steps), the same pattern the course uses for ``dbt run``.
- DAG dependencies use Datasets (data-aware scheduling, Airflow >= 2.4): the
  producer task's ``outlets`` trigger the consumer DAG. This replaces the
  TriggerDagRunOperator / ExternalTaskSensor pairing from Week 4 without fixed timers.
- ``max_active_runs=1``: steps overwrite their outputs, so two runs of one DAG
  must never overlap.
- Run-time knobs are Airflow Variables read through Jinja templates
  (``{{ var.value.get(...) }}``), which are resolved when the task runs, not at
  every DAG-file parse (top-level ``Variable.get`` hits the metadata DB on each parse).
  No credentials are involved (public data), so no Airflow Connections are needed.
"""

from datetime import datetime, timedelta

from airflow.datasets import Dataset

DEFAULT_ARGS = {
    "owner": "lbviral",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    # Guard against a hung Spark job blocking the (sequential) executor forever.
    # The real-data ETL took ~42 min on a 14-core host; ingest overrides this.
    "execution_timeout": timedelta(hours=4),
}
START = datetime(2026, 11, 1)
# Keyword arguments every lbviral DAG shares.
DAG_KWARGS = {"start_date": START, "catchup": False, "max_active_runs": 1, "default_args": DEFAULT_ARGS}

# Data-aware scheduling: each DAG publishes a Dataset the next one waits on.
RAW = Dataset("file:///opt/lbviral/data/raw/manifest.json")
GOLD = Dataset("file:///opt/lbviral/data/gold/track_week_features")
# No "@" in the URI: Airflow parses "name@alias" as user@host and strips it as auth info.
MODEL = Dataset("mlflow://registry/viral_track/champion")


def py(module: str, args: str = "") -> str:
    """Bash command that runs one pipeline step as a module."""
    return f"cd /opt/lbviral && python -m {module} {args}".strip()


def var_flag(flag: str, variable: str) -> str:
    """Jinja: ``<flag> <value>`` if Airflow Variable ``variable`` is set, else nothing."""
    return (
        f"{{% if var.value.get('{variable}', '') %}}{flag} {{{{ var.value.get('{variable}') }}}}{{% endif %}}"
    )


def var_env(env: str, variable: str) -> str:
    """Jinja: ``export ENV=<value> &&`` if Airflow Variable ``variable`` is set, else nothing."""
    return (
        f"{{% if var.value.get('{variable}', '') %}}export {env}={{{{ var.value.get('{variable}') }}}} && "
        "{% endif %}"
    )
