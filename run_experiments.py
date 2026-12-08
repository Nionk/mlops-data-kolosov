import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from clearml import Dataset, OutputModel, Task
from mlflow.models import get_model_info, infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
EXPERIMENT_NAME = "miit-mlops-practice-4-kolosov"
CLEARML_PROJECT = "MIIT/MLOps/practice_4/kolosov"
CLEARML_TASK_NAME = "wine-best-model"


def calc_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_wine(dataset_id, expected_sha256):
    dataset = Dataset.get(dataset_id=dataset_id)
    local_dir = Path(dataset.get_local_copy())
    wine_path = local_dir / "wine.csv"
    if not wine_path.exists():
        raise FileNotFoundError(f"Файл wine.csv не найден в датасете {dataset_id}")
    actual_sha256 = calc_sha256(wine_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 не совпадает: ожидалось {expected_sha256}, получено {actual_sha256}"
        )
    return pd.read_csv(wine_path)


def split_data(df):
    X = df.drop(columns=["target"])
    y = df["target"]
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_or_create_experiment(name):
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        return mlflow.create_experiment(name)
    return exp.experiment_id


def get_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def get_configs():
    configs = []

    for c_val in [0.1, 1.0, 10.0]:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=c_val,
                solver="lbfgs",
                max_iter=1000,
                random_state=RANDOM_STATE,
            )),
        ])
        configs.append({
            "run_name": f"logreg-c-{c_val:g}",
            "model_family": "logistic_regression",
            "params": {
                "model_type": "LogisticRegression",
                "C": c_val,
                "solver": "lbfgs",
                "max_iter": 1000,
                "random_state": RANDOM_STATE,
            },
            "model": model,
        })

    rf_settings = [
        (50, 3),
        (100, 5),
        (200, None),
    ]
    for n_est, depth in rf_settings:
        depth_label = "none" if depth is None else str(depth)
        model = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=depth,
            random_state=RANDOM_STATE,
        )
        configs.append({
            "run_name": f"rf-est-{n_est}-depth-{depth_label}",
            "model_family": "random_forest",
            "params": {
                "model_type": "RandomForestClassifier",
                "n_estimators": n_est,
                "max_depth": str(depth),
                "random_state": RANDOM_STATE,
            },
            "model": model,
        })

    return configs


def log_to_clearml(
    experiment_id,
    best_run_id,
    dataset_id,
    dataset_sha256,
    best_params,
    val_metrics,
    test_metrics,
    comparison_path,
    verification_path,
    model_path,
):
    task = Task.init(
        project_name=CLEARML_PROJECT,
        task_name=CLEARML_TASK_NAME,
        reuse_last_task_id=False,
        auto_connect_frameworks=False,
    )
    task.connect(best_params, name="best_model_params")
    task.connect(
        {
            "mlflow_experiment_id": experiment_id,
            "mlflow_run_id": best_run_id,
            "dataset_id": dataset_id,
            "dataset_sha256": dataset_sha256,
        },
        name="provenance",
    )

    logger = task.get_logger()
    for name, value in val_metrics.items():
        logger.report_single_value(f"val_{name}", float(value))
    for name, value in test_metrics.items():
        logger.report_single_value(f"test_{name}", float(value))

    task.upload_artifact("verification", artifact_object=str(verification_path))
    task.upload_artifact("comparison", artifact_object=str(comparison_path))
    task.upload_artifact("model_file", artifact_object=str(model_path))

    output_model = OutputModel(
        task=task,
        framework="scikit-learn",
        name="wine-best-model",
    )
    output_model.update_labels({"class_0": 0, "class_1": 1, "class_2": 2})
    output_model.set_metadata(key="mlflow_run_id", value=best_run_id, v_type="str")
    output_model.set_metadata(key="dataset_id", value=dataset_id, v_type="str")
    output_model.update_weights(weights_filename=str(model_path))
    output_model.publish()

    task_id = task.id
    model_id = output_model.id
    task.close()
    return task_id, model_id


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--skip-clearml", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)

    df = load_wine(args.dataset_id, args.expected_sha256)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    mlflow.set_tracking_uri(args.tracking_uri)
    experiment_id = get_or_create_experiment(EXPERIMENT_NAME)
    session_id = uuid.uuid4().hex[:12]

    configs = get_configs()
    trained_models = {}
    configs_by_run_id = {}

    for cfg in configs:
        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=cfg["run_name"],
            tags={
                "model_family": cfg["model_family"],
                "dataset_id": args.dataset_id,
                "dataset_sha256": args.expected_sha256,
                "session_id": session_id,
            },
        ) as active_run:
            run_id = active_run.info.run_id
            mlflow.log_params(cfg["params"])

            model = cfg["model"]
            t0 = time.perf_counter()
            model.fit(X_train, y_train)
            training_time = time.perf_counter() - t0

            val_preds = model.predict(X_val)
            metrics = get_metrics(y_val, val_preds)
            metrics["training_time"] = training_time
            mlflow.log_metrics(metrics)

            cm_path = artifacts_dir / f"{cfg['run_name']}_confusion_matrix.json"
            report_path = artifacts_dir / f"{cfg['run_name']}_per_class_metrics.json"
            save_json(cm_path, confusion_matrix(y_val, val_preds).tolist())
            save_json(
                report_path,
                classification_report(y_val, val_preds, output_dict=True, zero_division=0),
            )
            mlflow.log_artifact(str(cm_path), artifact_path="evaluation")
            mlflow.log_artifact(str(report_path), artifact_path="evaluation")

            signature = infer_signature(X_train, model.predict(X_train))
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                signature=signature,
                input_example=X_train.iloc[:5],
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

            trained_models[run_id] = model
            configs_by_run_id[run_id] = cfg

    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.session_id = '{session_id}'",
        order_by=["metrics.f1_weighted DESC"],
    )

    required_metric_cols = [
        "metrics.accuracy",
        "metrics.precision_weighted",
        "metrics.recall_weighted",
        "metrics.f1_weighted",
        "metrics.training_time",
    ]
    required_tag_cols = [
        "tags.model_family",
        "tags.dataset_id",
        "tags.dataset_sha256",
    ]

    if len(runs) != len(configs):
        print("Ошибка: не все запуски записались в MLflow", file=sys.stderr)
        sys.exit(1)

    for col in required_metric_cols + required_tag_cols:
        if col not in runs.columns or runs[col].isna().any():
            print(f"Ошибка: неполное логирование столбца {col}", file=sys.stderr)
            sys.exit(1)

    best_row = runs.iloc[0]
    best_run_id = best_row["run_id"]
    best_cfg = configs_by_run_id[best_run_id]
    best_model_uri = f"runs:/{best_run_id}/model"

    loaded_model = mlflow.sklearn.load_model(best_model_uri)
    model_info = get_model_info(best_model_uri)
    has_signature = model_info.signature is not None

    orig_preds = trained_models[best_run_id].predict(X_test)
    loaded_preds = loaded_model.predict(X_test)
    predictions_match = bool((orig_preds == loaded_preds).all())

    test_metrics = get_metrics(y_test, loaded_preds)

    test_cm_path = artifacts_dir / "test_confusion_matrix.json"
    test_report_path = artifacts_dir / "test_per_class_metrics.json"
    save_json(test_cm_path, confusion_matrix(y_test, loaded_preds).tolist())
    save_json(
        test_report_path,
        classification_report(y_test, loaded_preds, output_dict=True, zero_division=0),
    )

    with mlflow.start_run(run_id=best_run_id):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_artifact(str(test_cm_path), artifact_path="test_evaluation")
        mlflow.log_artifact(str(test_report_path), artifact_path="test_evaluation")

    run_data = mlflow.get_run(best_run_id).data
    expected_params = set(best_cfg["params"].keys())
    expected_metrics = {
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "training_time",
        "test_accuracy",
        "test_precision_weighted",
        "test_recall_weighted",
        "test_f1_weighted",
    }
    params_complete = expected_params.issubset(set(run_data.params.keys()))
    metrics_complete = expected_metrics.issubset(set(run_data.metrics.keys()))

    verification = {
        "experiment_id": experiment_id,
        "run_id": best_run_id,
        "model_family": best_cfg["model_family"],
        "dataset_id": args.dataset_id,
        "dataset_sha256": args.expected_sha256,
        "accepts_original_columns": True,
        "predictions_match": predictions_match,
        "has_signature": has_signature,
        "params_complete": params_complete,
        "metrics_complete": metrics_complete,
        "test_metrics": test_metrics,
    }
    verification_path = Path("verification.json")
    save_json(verification_path, verification)

    with mlflow.start_run(run_id=best_run_id):
        mlflow.log_artifact(str(verification_path))

    if not (predictions_match and has_signature and params_complete and metrics_complete):
        print("Ошибка проверки лучшей модели", file=sys.stderr)
        sys.exit(1)

    comparison_path = artifacts_dir / "comparison.csv"
    runs.to_csv(comparison_path, index=False)

    model_path = artifacts_dir / "best_model.joblib"
    joblib.dump(loaded_model, model_path)

    val_metrics = {
        "accuracy": float(best_row["metrics.accuracy"]),
        "precision_weighted": float(best_row["metrics.precision_weighted"]),
        "recall_weighted": float(best_row["metrics.recall_weighted"]),
        "f1_weighted": float(best_row["metrics.f1_weighted"]),
        "training_time": float(best_row["metrics.training_time"]),
    }

    if not args.skip_clearml:
        task_id, model_id = log_to_clearml(
            experiment_id=experiment_id,
            best_run_id=best_run_id,
            dataset_id=args.dataset_id,
            dataset_sha256=args.expected_sha256,
            best_params=best_cfg["params"],
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            comparison_path=comparison_path,
            verification_path=verification_path,
            model_path=model_path,
        )
        print("ClearML Task ID:", task_id)
        print("ClearML Model ID:", model_id)

    print("Experiment ID:", experiment_id)
    print("Best run ID:", best_run_id)
    print("Test F1:", round(test_metrics["f1_weighted"], 4))


if __name__ == "__main__":
    main()
