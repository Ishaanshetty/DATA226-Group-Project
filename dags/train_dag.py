"""Train + register (champion/challenger) whenever the gold table is rebuilt.

Training arguments come from the trigger conf (``{"train_args": "--neg-frac 0.5"}``)
or, for Dataset-triggered runs, from the Airflow Variable ``lbviral_train_args``.
"""

from _common import DAG_KWARGS, GOLD, MODEL, py
from airflow import DAG
from airflow.operators.bash import BashOperator

TRAIN_ARGS = (
    "{{ (dag_run.conf.get('train_args') if dag_run and dag_run.conf else '')"
    " or var.value.get('lbviral_train_args', '') }}"
)

with DAG(
    dag_id="lbviral_train",
    schedule=[GOLD],
    tags=["lbviral", "mlflow"],
    doc_md=__doc__,
    **DAG_KWARGS,
) as dag:
    BashOperator(
        task_id="train_and_register",
        bash_command=py("lbviral.ml.train", TRAIN_ARGS),
        outlets=[MODEL],
    )
