"""Entraînement (essai de fumée sur CPU), reproductibilité, suivi MLflow et évaluation de bout en bout.

Ignorés si PyTorch n'est pas installé (pip install -r requirements-fusion.txt) ; le test MLflow l'est aussi sans MLflow.
"""
import json

import pytest
import yaml

torch = pytest.importorskip("torch")

from src.common.config import ROOT  # noqa: E402
from src.evaluate import evaluate_all  # noqa: E402
from src.models.config import deep_merge  # noqa: E402
from src.train import train_one  # noqa: E402

VARIANTS = ["unimodal_image", "unimodal_text", "fusion_simple", "fusion_retenue"]
TC = dict(epochs=1, patience=3, lr=1e-3, weight_decay=0.01, grad_clip=1.0)


@pytest.fixture()
def cfg():
    base = yaml.safe_load(open(ROOT / "configs" / "model.yaml", encoding="utf-8"))
    return deep_merge(base, {"fusion": {"dim": 32, "heads": 4}, "data": {"batch_size": 4}})


def run(feats, tmp, cfg, variant, seed=1, epochs=1, tracking=False, exp=None, tc=None):
    return train_one(variant, seed, cfg, tc or TC, feats[0], tmp / "models", tmp / "reports", exp or {}, epochs=epochs,
                     tracking=tracking, log=lambda *_: None)


@pytest.mark.parametrize("variant", VARIANTS)
def test_smoke_training_writes_checkpoint_and_log(feats, tmp_path, cfg, variant):
    s = run(feats, tmp_path, cfg, variant)
    assert (tmp_path / "models" / f"{variant}_seed1.pt").exists()
    assert 0.0 <= s["best_val_auroc"] <= 1.0 and s["epochs_run"] == 1 and s["n_params"] > 0
    assert torch.isfinite(torch.tensor(s["history"][0]["train_loss"]))
    saved = json.loads((tmp_path / "reports" / "train_logs" / f"{variant}_seed1.json").read_text())
    assert saved["variant"] == variant and saved["history"][0]["epoch"] == 1


def test_training_is_reproducible_with_the_same_seed(feats, tmp_path, cfg):
    a = run(feats, tmp_path / "a", cfg, "fusion_retenue", seed=5, epochs=2)
    b = run(feats, tmp_path / "b", cfg, "fusion_retenue", seed=5, epochs=2)
    assert [h["train_loss"] for h in a["history"]] == pytest.approx([h["train_loss"] for h in b["history"]], abs=1e-6)
    assert [h["val_auroc"] for h in a["history"]] == pytest.approx([h["val_auroc"] for h in b["history"]], abs=1e-6)


def test_early_stopping_stops_before_the_epoch_budget(feats, tmp_path, cfg):
    s = run(feats, tmp_path, cfg, "unimodal_text", epochs=30, tc={**TC, "patience": 1, "lr": 1e-9})
    assert s["epochs_run"] < 30                                  # lr quasi nul : plus d'amélioration, arrêt anticipé


def test_mlflow_run_records_params_metrics_artifacts_and_traceability(feats, tmp_path, cfg):
    mlflow = pytest.importorskip("mlflow")
    uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    exp = {"experiment": {"tracking_uri": uri, "artifact_location": str(tmp_path / "artifacts"), "name": "test-moderation"}}
    run(feats, tmp_path, cfg, "fusion_retenue", tracking=True, exp=exp)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    runs = client.search_runs([client.get_experiment_by_name("test-moderation").experiment_id])
    assert len(runs) == 1
    r = runs[0]
    assert r.data.tags["model_type"] == "fusion-retenue" and "git_commit" in r.data.tags and "dvc_lock_sha256" in r.data.tags
    assert r.data.params["variant"] == "fusion_retenue" and r.data.params["fusion.name"] == "cross_attention"
    assert "val_auroc" in r.data.metrics and "best_val_auroc" in r.data.metrics
    assert "fusion_retenue_seed1.pt" in [a.path for a in client.list_artifacts(r.info.run_id)]


def test_evaluate_all_end_to_end_on_the_synthetic_cache(feats, tmp_path, cfg):
    tc = {**TC, "variants": VARIANTS, "seeds": [1, 2]}
    for v in VARIANTS:
        for s in (1, 2):
            run(feats, tmp_path, cfg, v, seed=s, tc=tc)
    table, metrics, details = evaluate_all(cfg, tc, feats[0], tmp_path / "models", tmp_path / "reports", {}, tracking=False)
    assert len(table) == 5 and (tmp_path / "reports" / "metrics.json").exists() and (tmp_path / "reports" / "results_table.md").exists()
    assert set(details["masking"]) == {"fusion_simple", "fusion_retenue"}
    assert set(json.loads((tmp_path / "reports" / "metrics.json").read_text())) >= {"unimodal_image", "fusion_retenue", "masking"}


def test_cli_train_then_evaluate_with_mlflow_tracking(feats, tmp_path, monkeypatch, cfg):
    """Même chemin que `python -m src.train` puis `python -m src.evaluate`, suivi MLflow activé (régression KeyError)."""
    import shutil
    mlflow = pytest.importorskip("mlflow")
    from src import evaluate as evaluate_mod
    from src import train as train_mod
    from src.common.config import load_config as real_load
    shutil.copytree(feats[0], tmp_path / "data" / "features")
    monkeypatch.setenv("DATA_BASE", str(tmp_path / "data"))
    monkeypatch.setenv("REPORTS_DIR", str(tmp_path / "reports"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    params = real_load()
    params["train"].update(epochs=1, patience=2, lr=1e-3, variants=["unimodal_text"], seeds=[1])
    params["experiment"] = {"tracking_uri": uri, "artifact_location": str(tmp_path / "artifacts"), "name": "cli"}

    def fake_load(path="configs/params.yaml"):
        return cfg if path.endswith("model.yaml") else params

    monkeypatch.setattr(train_mod, "load_config", fake_load)
    monkeypatch.setattr(evaluate_mod, "load_config", fake_load)
    train_mod.main(["--variant", "unimodal_text", "--seed", "1", "--epochs", "1"])
    evaluate_mod.main([])
    assert (tmp_path / "models" / "unimodal_text_seed1.pt").exists() and (tmp_path / "reports" / "metrics.json").exists()
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    names = {r.info.run_name for r in client.search_runs([client.get_experiment_by_name("cli").experiment_id])}
    assert names == {"unimodal_text_seed1", "evaluation"}
