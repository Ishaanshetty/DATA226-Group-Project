"""MLflow Model Registry: promote a new version to the champion alias only if it wins.

Uses registry *aliases* (``@champion`` / ``@challenger``), the Week 9 pattern that
replaces the deprecated Staging/Production stages. Consumers (batch scoring,
streaming, API) always load ``models:/viral_track@champion``, so promotion and
rollback are a single alias move::

    MlflowClient().set_registered_model_alias("viral_track", "champion", <old version>)
"""

from __future__ import annotations

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from lbviral.config import SERVICES

METRIC = "test_auc_pr"
CHALLENGER_ALIAS = "challenger"
# Run params that define the label. AUC-PR is only comparable when these match.
LABEL_PARAMS = ("label_growth_ratio", "label_min_future_listeners")


def current_champion_score(client: MlflowClient) -> float | None:
    try:
        mv = client.get_model_version_by_alias(SERVICES.model_name, SERVICES.model_alias)
    except MlflowException:
        return None
    return client.get_run(mv.run_id).data.metrics.get(METRIC)


def _champion_label_params(client: MlflowClient) -> dict[str, str]:
    try:
        mv = client.get_model_version_by_alias(SERVICES.model_name, SERVICES.model_alias)
    except MlflowException:
        return {}
    params = client.get_run(mv.run_id).data.params
    return {k: params[k] for k in LABEL_PARAMS if k in params}


def register_if_better(model_uri: str, score: float, tags: dict | None = None) -> None:
    """Register ``model_uri`` as a new version; move ``@champion`` to it only if it beats the champion.

    ``tags`` (e.g. best model, test weeks, label thresholds) are stored on the model version so
    the registry shows what each version was trained and evaluated on. A version whose label
    definition differs from the champion's is never promoted automatically, because its AUC-PR
    is measured against a different base rate.
    """
    client = MlflowClient(tracking_uri=SERVICES.mlflow_uri)
    champion = current_champion_score(client)
    champ_label = _champion_label_params(client)
    mv = mlflow.register_model(model_uri, SERVICES.model_name)
    client.set_model_version_tag(SERVICES.model_name, mv.version, METRIC, f"{score:.5f}")
    for k, v in (tags or {}).items():
        client.set_model_version_tag(SERVICES.model_name, mv.version, k, str(v))

    new_label = {k: str(tags[k]) for k in LABEL_PARAMS if tags and k in tags}
    mismatch = {k: (champ_label[k], new_label[k]) for k in new_label
                if k in champ_label and champ_label[k] != new_label[k]}
    if champion is not None and mismatch:
        client.set_model_version_tag(SERVICES.model_name, mv.version, "status", "label-mismatch")
        client.set_registered_model_alias(SERVICES.model_name, CHALLENGER_ALIAS, mv.version)
        print(f"version {mv.version} kept as @{CHALLENGER_ALIAS}: label differs from champion {mismatch}")
    elif champion is None or score > champion:
        client.set_registered_model_alias(SERVICES.model_name, SERVICES.model_alias, mv.version)
        print(f"version {mv.version} promoted to @{SERVICES.model_alias} ({METRIC} {score:.4f} > {champion})")
    else:
        client.set_model_version_tag(SERVICES.model_name, mv.version, "status", "challenger-lost")
        client.set_registered_model_alias(SERVICES.model_name, CHALLENGER_ALIAS, mv.version)
        print(f"version {mv.version} kept as @{CHALLENGER_ALIAS} ({METRIC} {score:.4f} <= champion {champion:.4f})")
