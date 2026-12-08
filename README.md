# Практики 3 и 4

## Восстановление окружения

```bash
poetry install
poetry run python --version
poetry run python -m pip check
```

## Восстановление данных

Через DVC:

```bash
poetry run dvc pull
poetry run python check_data.py
```

Через ClearML (предварительно выполнить `clearml-init` или задать переменные окружения ClearML):
датасет `wine.csv` скачивается автоматически в `run_experiments.py` по `--dataset-id`.

## Запуск MLflow Tracking Server

```bash
poetry run mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

## Запуск экспериментов

```bash
poetry run python run_experiments.py --tracking-uri http://127.0.0.1:5000 --dataset-id 8cad7646de6f45a59946db9bc050b37c --expected-sha256 38860ba04ace4d402242340bcf40be4bd6f4ebde9144a3dc89dc12c20f7f8e60
```

## Запуск тестов

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 poetry run pytest -v
```
