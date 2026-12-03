"""Spark batch ETL: bronze -> silver -> gold (features + labels). Runs when new raw data lands.

Medallion layers on parquet (the lecture's raw -> curation -> analytics schemas):
bronze = typed raw listens, silver = cleaned/deduplicated with track keys,
gold = track-week features and labels. Each task is a full-refresh overwrite.
"""

from _common import DAG_KWARGS, GOLD, RAW, py
from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="lbviral_etl",
    schedule=[RAW],
    tags=["lbviral", "spark"],
    doc_md=__doc__,
    **DAG_KWARGS,
) as dag:
    bronze = BashOperator(task_id="bronze", bash_command=py("lbviral.etl.bronze"))
    silver = BashOperator(task_id="silver", bash_command=py("lbviral.etl.silver"))
    gold = BashOperator(task_id="gold_features", bash_command=py("lbviral.etl.features"), outlets=[GOLD])
    bronze >> silver >> gold
