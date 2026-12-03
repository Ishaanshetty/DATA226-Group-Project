"""Loads the champion Spark ML pipeline from the MLflow registry for online scoring."""

from __future__ import annotations

import logging
import threading
import time

from lbviral.config import FEATURE_COLS, SERVICES

log = logging.getLogger(__name__)


class ModelService:
    """Lazy, thread-safe holder for the champion model.

    MLflow's pyfunc wrapper for Spark models only returns the predicted class,
    so we load the native PipelineModel and read the positive-class probability.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.model = None
        self.spark = None
        self.version: str | None = None
        self.error: str | None = None

    def load(self, retries: int = 30, wait: float = 10.0) -> None:
        import mlflow
        import mlflow.spark
        from mlflow.tracking import MlflowClient

        from lbviral.spark import get_spark

        mlflow.set_tracking_uri(SERVICES.mlflow_uri)
        for attempt in range(retries):
            try:
                mv = MlflowClient().get_model_version_by_alias(SERVICES.model_name, SERVICES.model_alias)
                spark = get_spark("lbviral-api", master="local[2]")
                model = mlflow.spark.load_model(f"models:/{SERVICES.model_name}@{SERVICES.model_alias}")
                with self._lock:
                    self.spark, self.model, self.version, self.error = spark, model, mv.version, None
                log.info("loaded %s v%s", SERVICES.model_name, mv.version)
                return
            except Exception as exc:  # registry not ready yet / no champion yet
                self.error = str(exc)
                log.warning("model not available (attempt %d): %s", attempt + 1, exc)
                time.sleep(wait)

    @property
    def ready(self) -> bool:
        return self.model is not None

    def predict(self, rows: list[dict]) -> list[float]:
        from pyspark.ml.functions import vector_to_array

        if not self.ready:
            raise RuntimeError(self.error or "model not loaded")
        with self._lock:
            df = self.spark.createDataFrame([[float(r.get(c) or 0.0) for c in FEATURE_COLS] for r in rows],
                                            FEATURE_COLS)
            out = self.model.transform(df).select(vector_to_array("probability").getItem(1).alias("p"))
            return [float(r.p) for r in out.collect()]
