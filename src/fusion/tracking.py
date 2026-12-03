"""Suivi d'expériences MLflow (optionnel : sans MLflow installé, le code s'exécute quand même) avec traçabilité :
hash du commit Git, état du dépôt et empreinte de dvc.lock (version des données et du pipeline).

Stockage : base SQLite (le stockage par fichiers ./mlruns est déprécié par MLflow 3). Les chemins relatifs de la
configuration sont résolus par rapport à la racine du dépôt, pour que les exécutions soient indépendantes du dossier courant.
"""
import hashlib
import subprocess
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SQLITE = "sqlite:///"


def trace_info(root=None):
    root = Path(root) if root else ROOT

    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return "n/a"

    lock = root / "dvc.lock"
    status = git("status", "--porcelain", "--untracked-files=no")
    return dict(git_commit=git("rev-parse", "HEAD"), git_dirty=str(status not in ("", "n/a")),
                dvc_lock_sha256=hashlib.sha256(lock.read_bytes()).hexdigest() if lock.exists() else "n/a")


def resolve_tracking(exp):
    """(URI de suivi, URI des artefacts) avec les chemins relatifs résolus par rapport à la racine du dépôt."""
    uri = exp["tracking_uri"]
    if uri.startswith(SQLITE):
        path = uri[len(SQLITE):]
        if not Path(path).is_absolute():
            uri = SQLITE + (ROOT / path).as_posix()
    art = exp.get("artifact_location")
    if art and "://" not in art:
        art = (Path(art) if Path(art).is_absolute() else ROOT / art).as_uri()
    return uri, art


@contextmanager
def tracked_run(cfg, run_name, params=None, tags=None):
    try:
        import mlflow
    except ImportError:
        yield None
        return
    exp = cfg.get("experiment", cfg)      # accepte la configuration complète (params.yaml) ou son seul bloc `experiment`
    uri, art = resolve_tracking(exp)
    name = exp["name"]
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=art)
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags({**trace_info(), **(tags or {})})
        if params:
            mlflow.log_params({str(k)[:250]: str(v)[:450] for k, v in params.items()})
        yield mlflow
