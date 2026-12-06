"""Thin MLflow wrapper. Every training run logs its settings, per-epoch metrics and files.

MLflow is optional at run time: with USE_MLFLOW=0, or if the tracking store cannot be opened,
training still runs and only prints a warning. Browse the runs with:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import warnings

from src import config


class Tracker:
    def __init__(self, run_name: str, params: dict):
        self.mlflow = None
        if not config.USE_MLFLOW:
            return
        try:
            import mlflow
            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
            mlflow.start_run(run_name=run_name)
            mlflow.log_params(params)
            self.mlflow = mlflow
        except Exception as e:  # tracking must never stop a training run
            warnings.warn(f"MLflow disabled for this run: {e}")

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        if self.mlflow:
            self.mlflow.log_metrics(metrics, step=step)

    def log_artifacts(self, paths) -> None:
        if self.mlflow:
            for p in paths:
                self.mlflow.log_artifact(str(p))

    def end(self) -> None:
        if self.mlflow:
            self.mlflow.end_run()
