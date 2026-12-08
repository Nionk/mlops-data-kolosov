import os

import mlflow
from mlflow.tracking import MlflowClient

EXPERIMENT_NAME = "miit-mlops-practice-4-kolosov"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


def get_latest_session_runs():
    mlflow.set_tracking_uri(TRACKING_URI)
    exp = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    assert exp is not None
    all_runs = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=["start_time DESC"],
    )
    assert len(all_runs) >= 6
    latest_session = all_runs.iloc[0]["tags.session_id"]
    session_runs = all_runs[all_runs["tags.session_id"] == latest_session]
    return exp.experiment_id, session_runs


def test_experiment_and_run_counts():
    _, runs = get_latest_session_runs()
    assert len(runs) == 6
    families = runs["tags.model_family"].value_counts().to_dict()
    assert families.get("logistic_regression") == 3
    assert families.get("random_forest") == 3


def test_required_metrics_and_tags():
    _, runs = get_latest_session_runs()
    required_cols = [
        "metrics.accuracy",
        "metrics.precision_weighted",
        "metrics.recall_weighted",
        "metrics.f1_weighted",
        "metrics.training_time",
        "tags.model_family",
        "tags.dataset_id",
        "tags.dataset_sha256",
    ]
    for col in required_cols:
        assert col in runs.columns
        assert runs[col].notna().all()


def test_required_params():
    _, runs = get_latest_session_runs()
    for _, row in runs.iterrows():
        assert row["params.random_state"] == "42"
        if row["tags.model_family"] == "logistic_regression":
            assert row["params.model_type"] == "LogisticRegression"
            assert row["params.C"] is not None
            assert row["params.solver"] is not None
            assert row["params.max_iter"] is not None
        if row["tags.model_family"] == "random_forest":
            assert row["params.model_type"] == "RandomForestClassifier"
            assert row["params.n_estimators"] is not None
            assert row["params.max_depth"] is not None


def test_best_run_artifacts_and_test_metrics():
    _, runs = get_latest_session_runs()
    best_runs = runs[runs["metrics.test_f1_weighted"].notna()]
    assert len(best_runs) == 1
    best_row = best_runs.iloc[0]
    best_run_id = best_row["run_id"]

    for col in [
        "metrics.test_accuracy",
        "metrics.test_precision_weighted",
        "metrics.test_recall_weighted",
        "metrics.test_f1_weighted",
    ]:
        assert best_row[col] is not None

    client = MlflowClient(tracking_uri=TRACKING_URI)
    artifact_paths = [a.path for a in client.list_artifacts(best_run_id)]
    assert "verification.json" in artifact_paths
    assert "evaluation" in artifact_paths
    assert "test_evaluation" in artifact_paths
