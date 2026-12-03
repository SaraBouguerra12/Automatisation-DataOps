"""Suivi MLflow (base SQLite) : résolution des chemins, traçabilité, métriques et artefacts (sans PyTorch)."""
import pytest

from src.fusion.tracking import ROOT, resolve_tracking, trace_info, tracked_run


def test_relative_paths_are_resolved_against_the_repository_root():
    uri, art = resolve_tracking({"tracking_uri": "sqlite:///mlflow.db", "artifact_location": "mlartifacts"})
    assert uri == "sqlite:///" + (ROOT / "mlflow.db").as_posix()
    assert art == (ROOT / "mlartifacts").as_uri()
    uri2, art2 = resolve_tracking({"tracking_uri": "http://localhost:5000"})
    assert uri2 == "http://localhost:5000" and art2 is None


def test_trace_info_has_commit_state_and_data_version():
    t = trace_info()
    assert set(t) == {"git_commit", "git_dirty", "dvc_lock_sha256"}


def test_tracked_run_logs_everything_with_a_sqlite_backend(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    cfg = {"experiment": {"tracking_uri": uri, "artifact_location": str(tmp_path / "artifacts"), "name": "t-tracking"}}
    note = tmp_path / "note.txt"
    note.write_text("ok", encoding="utf-8")
    with tracked_run(cfg, "run-1", {"lr": 0.001, "fusion.name": "cross_attention"}, {"model_type": "fusion-retenue"}) as mlf:
        mlf.log_metric("val_auroc", 0.7, step=1)
        mlf.log_metric("val_auroc", 0.75, step=2)
        mlf.log_artifact(str(note))
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    runs = client.search_runs([client.get_experiment_by_name("t-tracking").experiment_id])
    assert len(runs) == 1
    r = runs[0]
    assert r.data.tags["model_type"] == "fusion-retenue" and "git_commit" in r.data.tags and "dvc_lock_sha256" in r.data.tags
    assert r.data.params["fusion.name"] == "cross_attention" and r.data.metrics["val_auroc"] == 0.75
    assert "note.txt" in [a.path for a in client.list_artifacts(r.info.run_id)]
    assert len(client.get_metric_history(r.info.run_id, "val_auroc")) == 2


def test_tracked_run_accepts_the_experiment_block_alone(tmp_path):
    """Régression : train.py et evaluate.py passent cfg["experiment"] (sans clé englobante)."""
    mlflow = pytest.importorskip("mlflow")
    uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    exp = {"tracking_uri": uri, "artifact_location": str(tmp_path / "artifacts"), "name": "t-inner"}
    with tracked_run(exp, "run-inner", {"a": 1}) as mlf:
        mlf.log_metric("m", 1.0)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    assert len(client.search_runs([client.get_experiment_by_name("t-inner").experiment_id])) == 1
