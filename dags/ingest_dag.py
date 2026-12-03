"""Download the last ~6 months of the ListenBrainz spark dump (twice a month, like the dumps).

The dump is ``LB_DUMP_NAME`` (pinned in config / docker-compose). To pick up a newer
dump, set the Airflow Variable ``lbviral_dump_name`` (Admin -> Variables); the window
length can be overridden with ``lbviral_window_days``. If nothing new is fetched the
download task exits 99 and is marked *skipped*, so it emits no ``RAW`` Dataset event
and the ETL -> train -> score chain is not re-run on unchanged data.
"""

from _common import DAG_KWARGS, RAW, py, var_env, var_flag
from airflow import DAG
from airflow.operators.bash import BashOperator

DUMP = var_env("LB_DUMP_NAME", "lbviral_dump_name")
WINDOW = var_flag("--window-days", "lbviral_window_days")

with DAG(
    dag_id="lbviral_ingest",
    schedule="0 6 2,17 * *",  # dumps are published on the 1st and 15th
    tags=["lbviral", "ingest"],
    doc_md=__doc__,
    **DAG_KWARGS,
) as dag:
    plan = BashOperator(task_id="plan_window", bash_command=DUMP + py("lbviral.ingest.download", f"--dry-run {WINDOW}"))
    download = BashOperator(
        task_id="download_window",
        bash_command=DUMP + py("lbviral.ingest.download", f"--workers 4 --skip-if-unchanged {WINDOW}"),
        outlets=[RAW],
        execution_timeout=None,  # tens of GB over HTTP; resumable, so no hard limit
        skip_on_exit_code=99,
    )
    plan >> download
