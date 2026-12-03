"""Batch-score the latest week with the champion model and publish to Redis.

The API's leaderboard endpoints read Redis, so they update as soon as this runs.
The API's ``/predict`` holds the champion model in memory: after a new champion,
restart the ``api`` service (``make score`` does this; the Airflow container has no
Docker access, so this DAG does not).
"""

from _common import DAG_KWARGS, MODEL, py
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="lbviral_score",
    schedule=[MODEL],
    tags=["lbviral", "serving"],
    doc_md=__doc__,
    **DAG_KWARGS,
) as dag:
    BashOperator(task_id="batch_score", bash_command=py("lbviral.ml.batch_score"))
