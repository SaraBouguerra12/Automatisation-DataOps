"""Entraînement reproductible des modèles (partie D) avec suivi MLflow.

    python -m src.train --variant fusion_retenue --seed 1 [--epochs 5]
    python -m src.train --all             # les 4 modèles x graines de params.yaml (étape DVC `train`)
    python -m src.train --smoke           # essai de fumée : 1 époque, 64 exemples par ensemble, rien écrit dans models/
"""
import argparse
import contextlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.common.config import ROOT, get_paths, load_config
from src.data.augment import FeatureAugment
from src.data.dataset import MultimodalDataset, collate_fn, model_inputs, pos_weight_from_index, verify_split_integrity
from src.fusion.tracking import tracked_run
from src.models.config import resolve_config
from src.models.multimodal import build_model, compute_loss, count_parameters

TAGS = {"unimodal_image": "unimodal-image", "unimodal_text": "unimodal-texte", "fusion_simple": "fusion-simple",
        "fusion_retenue": "fusion-retenue"}


def models_dir():
    return Path(os.environ.get("MODELS_DIR", ROOT / "models"))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_loader_ex(split, features_dir, batch_size, shuffle, augment=None, seed=0, limit=None, force_missing=()):
    from torch.utils.data import DataLoader, Subset
    ds = MultimodalDataset(split, features_dir, augment=augment, force_missing=force_missing, seed=seed)
    if limit:
        ds = Subset(ds, range(min(limit, len(ds))))
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, generator=g)


@torch.no_grad()
def predict(model, loader, device="cpu"):
    model.eval()
    logits, ys, ids = [], [], []
    for b in loader:
        out = model(**{k: v.to(device) for k, v in model_inputs(b).items()})
        logits.append(out["logit"].cpu())
        ys.append(b["y"])
        ids += list(b["sample_id"])
    return torch.cat(logits).numpy(), torch.cat(ys).numpy(), ids


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        return None


def train_one(variant, seed, model_cfg, train_cfg, features_dir, out_dir, reports_dir, exp_cfg, epochs=None, limit=None,
              tracking=True, device="cpu", log=print, save_log=True):
    set_seed(seed)
    mcfg = resolve_config(model_cfg, variant)
    epochs = epochs or train_cfg["epochs"]
    bs = model_cfg["data"]["batch_size"]
    train_loader = make_loader_ex("train", features_dir, bs, True, FeatureAugment(**model_cfg["data"]["augment"]), seed, limit)
    val_loader = make_loader_ex("val", features_dir, bs, False, None, seed, limit)
    model = build_model(model_cfg, variant).to(device)
    pw = pos_weight_from_index(features_dir)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    name = f"{variant}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{name}.pt"
    params = {**flat(mcfg), **{f"train.{k}": v for k, v in flat(train_cfg).items()}, "variant": variant, "seed": seed,
              "epochs_max": epochs, "pos_weight": round(pw, 4), "n_params": count_parameters(model)}
    tags = dict(model_type=TAGS[variant], author=os.environ.get("USERNAME") or os.environ.get("USER") or "inconnu")
    history, best, best_epoch, bad = [], -1.0, 0, 0
    ctx = tracked_run(exp_cfg, name, params, tags) if tracking else contextlib.nullcontext(None)
    with ctx as mlf:
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            model.train()
            tot = n = 0
            for b in train_loader:
                b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
                loss, parts = compute_loss(model(**model_inputs(b)), b["y"], pw, mcfg["lambda_aux"])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
                opt.step()
                tot += parts["main"].item() * len(b["y"])
                n += len(b["y"])
            sched.step()
            vlog, yv, _ = predict(model, val_loader, device)
            val_auc = float(roc_auc_score(yv, vlog))
            val_loss = float(F.binary_cross_entropy_with_logits(torch.from_numpy(vlog), torch.from_numpy(yv), pos_weight=torch.tensor(pw)))
            rec = dict(epoch=epoch, train_loss=tot / n, val_loss=val_loss, val_auroc=val_auc, epoch_time_s=time.time() - t0,
                       lr=opt.param_groups[0]["lr"])
            if rss_mb() is not None:
                rec["rss_mb"] = rss_mb()
            history.append(rec)
            log(f"[{name}] epoch {epoch}/{epochs} | perte train {rec['train_loss']:.4f} | perte val {val_loss:.4f} | "
                f"AUROC val {val_auc:.4f} | {rec['epoch_time_s']:.1f} s")
            if mlf:
                for k, v in rec.items():
                    if k != "epoch":
                        mlf.log_metric(k, v, step=epoch)
            if val_auc > best + 1e-4:
                best, best_epoch, bad = val_auc, epoch, 0
                torch.save(dict(state_dict=model.state_dict(), variant=variant, seed=seed, val_auroc=best, epoch=epoch), ckpt)
            else:
                bad += 1
                if bad >= train_cfg["patience"]:
                    log(f"[{name}] arrêt anticipé (pas d'amélioration depuis {bad} époques)")
                    break
        summary = dict(variant=variant, seed=seed, n_params=count_parameters(model), best_epoch=best_epoch, best_val_auroc=best,
                       epochs_run=len(history), epoch_time_s=float(np.mean([h["epoch_time_s"] for h in history])), history=history)
        log_path = reports_dir / "train_logs" / f"{name}.json"
        if save_log:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if mlf:
            mlf.log_metrics({"best_val_auroc": best, "best_epoch": best_epoch})
            mlf.log_artifact(str(ckpt))
            mlf.log_artifact(str(ROOT / "configs" / "model.yaml"))
            if save_log:
                mlf.log_artifact(str(log_path))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=sorted(TAGS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--all", action="store_true", help="tous les modèles x toutes les graines de params.yaml")
    ap.add_argument("--smoke", action="store_true", help="essai de fumée (1 époque, petit échantillon, sans suivi ni écriture dans models/)")
    ap.add_argument("--no-tracking", action="store_true")
    args = ap.parse_args(argv)
    cfg, model_cfg = load_config(), load_config("configs/model.yaml")
    P, tc = get_paths(cfg), cfg["train"]
    features_dir = P.base / "features"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    variants = [args.variant] if args.variant else list(tc["variants"])
    seeds = [args.seed] if args.seed is not None else list(tc["seeds"])
    if not (args.all or args.smoke or args.variant):
        ap.error("préciser --variant, --all ou --smoke")
    out_dir, epochs, limit = models_dir(), args.epochs, None
    if args.smoke:
        seeds, epochs, limit, out_dir = seeds[:1], 1, 64, models_dir() / "smoke"
    elif (P.processed / "manifest.parquet").exists():
        import pandas as pd
        verify_split_integrity(features_dir, pd.read_parquet(P.processed / "manifest.parquet"))
        print("Intégrité des ensembles vérifiée (identique au manifeste, aucune fuite).")
    for v in variants:
        for s in seeds:
            r = train_one(v, s, model_cfg, tc, features_dir, out_dir, P.reports, cfg["experiment"], epochs=epochs, limit=limit,
                          tracking=not (args.no_tracking or args.smoke), device=device, save_log=not args.smoke)
            print(f"==> {v} graine {s} : meilleur AUROC val {r['best_val_auroc']:.4f} (époque {r['best_epoch']}), "
                  f"{r['n_params']:,} paramètres, {r['epoch_time_s']:.1f} s/époque")


if __name__ == "__main__":
    main()
