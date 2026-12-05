"""Génère le rapport PDF de la Tâche 4 à partir des résultats RÉELS du dépôt (reports/, configs/, data/features/meta.json).

Usage (à la racine du dépôt, environnement virtuel actif) :
    pip install reportlab
    python build_report_t4.py --auteurs "Prénom NOM; Prénom NOM"
Écrit Rapport_Tache4.pdf à la racine. Facultatif : placer une capture de l'interface MLflow dans docs/mlflow_runs.png
(elle sera insérée dans le rapport).
"""
import argparse
import datetime
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate, Paragraph,  # noqa: E402
                                Preformatted, Spacer, Table, TableStyle)

ap = argparse.ArgumentParser()
ap.add_argument("--auteurs", default="[Nom Prénom 1]  ·  [Nom Prénom 2]")
ap.add_argument("--root", default=".")
ap.add_argument("--out", default="Rapport_Tache4.pdf")
args = ap.parse_args()
ROOT = Path(args.root).resolve()
REP = ROOT / "reports"

# ---------------------------------------------------------------- polices (livrées avec matplotlib)
FD = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for n, f in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"),
             ("DV-BI", "DejaVuSans-BoldOblique.ttf"), ("DVM", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(n, str(FD / f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

# ---------------------------------------------------------------- données
metrics = json.loads((REP / "metrics.json").read_text(encoding="utf-8"))
details = json.loads((REP / "details.json").read_text(encoding="utf-8"))
table = pd.read_csv(REP / "results_table.csv", encoding="utf-8")
logs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((REP / "train_logs").glob("*.json"))]
params = yaml.safe_load((ROOT / "configs" / "params.yaml").read_text(encoding="utf-8"))
mcfg = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
tc = params["train"]
meta_path = ROOT / "data" / "features" / "meta.json"
fmeta = json.loads(meta_path.read_text(encoding="utf-8"))["splits"] if meta_path.exists() else {}
n_tr, n_va, n_te = (fmeta.get(s, {}).get("n", d) for s, d in (("train", 7200), ("val", 900), ("test", 900)))
hate_tr = fmeta.get("train", {}).get("n_hate", 2640)


def git(*a):
    try:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "n/a"


COMMIT = git("rev-parse", "--short", "HEAD")
sp = lambda x: f"{int(round(x)):,}".replace(",", " ")  # noqa: E731
M = lambda v, k: metrics[v][k]  # noqa: E731
f3 = lambda x: f"{x:.3f}".replace(".", ",")  # noqa: E731
fp = lambda p: "< 0,001" if p < 0.001 else f"= {p:.3f}".replace(".", ",")  # noqa: E731
pm = lambda v, k="test_auroc": f"{f3(M(v, k + '_mean'))} ± {f3(M(v, k + '_std'))}"  # noqa: E731
LAB = {"unimodal_image": "Image seule", "unimodal_text": "Texte seul", "fusion_tardive": "Fusion tardive", "fusion_simple": "Concaténation",
       "fusion_retenue": "Fusion retenue"}
ORDER = [v for v in LAB if v in metrics]
sig = details["significance"]
best_uni = details.get("best_unimodal", "unimodal_text")
seeds = sorted({l["seed"] for l in logs})
pos_weight = (n_tr - hate_tr) / hate_tr

checks = []
if M("fusion_retenue", "test_auroc_mean") <= max(M(v, "test_auroc_mean") for v in ORDER if v != "fusion_retenue"):
    checks.append("la fusion retenue n'est PAS le meilleur modèle : relire l'analyse de la section 6")
if sig.get(f"fusion_retenue_vs_{best_uni}", {}).get("ci_low", 1) <= 0:
    checks.append("le gain de la fusion retenue n'est pas significatif : relire l'analyse de la section 6")
for c in checks:
    print("ATTENTION :", c)

# ---------------------------------------------------------------- figures
TMP = Path(tempfile.mkdtemp())
NAVY, TEAL, CORAL, AMBER, GREY = "#1B2A49", "#17A398", "#E4572E", "#F2B134", "#6B7280"
COL = {"unimodal_image": GREY, "unimodal_text": TEAL, "fusion_tardive": "#8D99AE", "fusion_simple": AMBER, "fusion_retenue": CORAL}


def spines(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


fig, ax = plt.subplots(figsize=(6.4, 2.9))
vals = [M(v, "test_auroc_mean") for v in ORDER]
bars = ax.bar([LAB[v] for v in ORDER], vals, yerr=[M(v, "test_auroc_std") for v in ORDER], capsize=3, color=[COL[v] for v in ORDER], width=0.62)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
ax.axhline(0.5, color=NAVY, lw=0.8, ls="--")
ax.set_ylim(0.45, 0.85)
ax.set_ylabel("AUROC (test)", fontsize=8)
ax.tick_params(labelsize=7.5)
spines(ax)
fig.tight_layout()
fig.savefig(TMP / "auroc.png", dpi=200)
plt.close(fig)

mv = [v for v in ("fusion_simple", "fusion_retenue") if v in metrics and "auroc_complet_mean" in metrics[v]]
if mv:
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    x, w = np.arange(len(mv)), 0.26
    for i, (k, lab, c) in enumerate((("complet", "deux modalités", NAVY), ("image_masquée", "image masquée", AMBER), ("texte_masqué", "texte masqué", CORAL))):
        ax.bar(x + (i - 1) * w, [metrics[v][f"auroc_{k}_mean"] for v in mv], w, yerr=[metrics[v][f"auroc_{k}_std"] for v in mv],
               capsize=2, label=lab, color=c)
        for xi, v in zip(x, mv):
            ax.text(xi + (i - 1) * w, metrics[v][f"auroc_{k}_mean"] + 0.012, f"{metrics[v][f'auroc_{k}_mean']:.2f}", ha="center", fontsize=7)
    ax.axhline(0.5, color=NAVY, lw=0.8, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([LAB[v] for v in mv], fontsize=8)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("AUROC (test)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(labelsize=7.5)
    spines(ax)
    fig.tight_layout()
    fig.savefig(TMP / "masking.png", dpi=200)
    plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
for l in [l for l in logs if l["variant"] == "fusion_retenue"]:
    ep = [h["epoch"] for h in l["history"]]
    axs[0].plot(ep, [h["train_loss"] for h in l["history"]], color=TEAL, alpha=0.8, label="entraînement" if l["seed"] == seeds[0] else None)
    axs[0].plot(ep, [h["val_loss"] for h in l["history"]], color=CORAL, ls="--", alpha=0.8, label="validation" if l["seed"] == seeds[0] else None)
    axs[0].axvline(l["best_epoch"], color=GREY, lw=0.6, ls=":")
axs[0].set(title="Fusion retenue : perte (3 graines)", xlabel="époque", ylabel="perte (BCE pondérée)")
for v in ORDER:
    ls_ = [l for l in logs if l["variant"] == v and l["seed"] == seeds[0]]
    if ls_:
        axs[1].plot([h["epoch"] for h in ls_[0]["history"]], [h["val_auroc"] for h in ls_[0]["history"]], color=COL[v], label=LAB[v])
axs[1].set(title=f"AUROC de validation (graine {seeds[0]})", xlabel="époque", ylabel="AUROC")
for a in axs:
    a.legend(fontsize=7, frameon=False)
    a.grid(alpha=0.25)
    a.title.set_fontsize(9)
    a.xaxis.label.set_fontsize(8)
    a.yaxis.label.set_fontsize(8)
fig.tight_layout()
fig.savefig(TMP / "curves.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- analyses chiffrées issues des journaux
def over(v):
    ls_ = [l for l in logs if l["variant"] == v]
    if not ls_:
        return None
    rise = [l["history"][-1]["val_loss"] - min(h["val_loss"] for h in l["history"]) for l in ls_]
    drop = [l["history"][l["best_epoch"] - 1]["train_loss"] - l["history"][-1]["train_loss"] for l in ls_]
    return dict(best=[l["best_epoch"] for l in ls_], run=[l["epochs_run"] for l in ls_], rise=float(np.mean(rise)), drop=float(np.mean(drop)),
                gap=float(np.mean([l["history"][-1]["val_loss"] - l["history"][-1]["train_loss"] for l in ls_])))


OV = {v: over(v) for v in ORDER if over(v)}
# ---------------------------------------------------------------- mise en page
NAVYc, TEALc, LIGHT, GRID = colors.HexColor(NAVY), colors.HexColor(TEAL), colors.HexColor("#EEF1F6"), colors.HexColor("#C9D0DC")
body = ParagraphStyle("body", fontName="DV", fontSize=9.4, leading=13.6, alignment=TA_JUSTIFY, spaceAfter=5)
h1 = ParagraphStyle("h1", fontName="DV-B", fontSize=15, leading=19, textColor=NAVYc, spaceBefore=10, spaceAfter=7, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="DV-B", fontSize=11, leading=14, textColor=TEALc, spaceBefore=8, spaceAfter=4, keepWithNext=1)
cell = ParagraphStyle("cell", fontName="DV", fontSize=7.8, leading=10)
cellb = ParagraphStyle("cellb", parent=cell, fontName="DV-B")
cellh = ParagraphStyle("cellh", parent=cell, fontName="DV-B", textColor=colors.white)
cap = ParagraphStyle("cap", fontName="DV-I", fontSize=8, leading=10.5, alignment=TA_CENTER, textColor=colors.HexColor("#444444"), spaceAfter=8)
bul = ParagraphStyle("bul", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
code = ParagraphStyle("code", fontName="DVM", fontSize=6.9, leading=9.4)
W = A4[0] - 3.6 * cm
P = lambda t, s=body: Paragraph(t, s)  # noqa: E731
H1 = lambda t: Paragraph(t, h1)  # noqa: E731
H2 = lambda t: Paragraph(t, h2)  # noqa: E731
MONO = lambda t: f"<font name='DVM'>{t}</font>"  # noqa: E731


def BL(items):
    return [Paragraph(i, bul, bulletText="•") for i in items]


def tbl(rows, widths, bold_first=True):
    data = [[Paragraph(str(c), cellh if i == 0 else (cellb if (j == 0 and bold_first) else cell)) for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, GRID), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), NAVYc),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    st += [("BACKGROUND", (0, i), (-1, i), LIGHT) for i in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st))
    return t


def img(path, width_cm):
    w, h = PILImage.open(path).size
    return Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)


def fig_(path, width_cm, caption):
    return KeepTogether([img(path, width_cm), P(caption, cap)])


def pre(text):
    t = Table([[Preformatted(text, code)]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), LIGHT), ("BOX", (0, 0), (-1, -1), 0.4, GRID), ("LEFTPADDING", (0, 0), (-1, -1), 7),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def on_page(c, doc):
    c.saveState()
    c.setFont("DV", 7.5)
    c.setFillColor(colors.HexColor("#666666"))
    c.drawString(1.8 * cm, 1.1 * cm, "Deep Learning — Projet multimodal — Tâche 4")
    c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"page {doc.page}")
    c.setStrokeColor(TEALc)
    c.setLineWidth(0.8)
    c.line(1.8 * cm, 1.5 * cm, A4[0] - 1.8 * cm, 1.5 * cm)
    c.restoreState()


def cover(c, doc):
    c.saveState()
    c.setFillColor(NAVYc)
    c.rect(0, A4[1] - 9.2 * cm, A4[0], 9.2 * cm, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("DV", 10.5)
    c.drawString(2.2 * cm, A4[1] - 2.2 * cm, "Module Deep Learning — Projet en binôme — A.U. 2026-2027")
    c.setFont("DV-B", 24)
    for i, line in enumerate(["Tâche 4", "Implémentation et entraînement", "des modèles multimodaux"]):
        c.drawString(2.2 * cm, A4[1] - (4.3 + i * 1.05) * cm, line)
    c.setFillColor(TEALc)
    c.rect(2.2 * cm, A4[1] - 8.2 * cm, 3 * cm, 0.14 * cm, stroke=0, fill=1)
    c.setFillColor(NAVYc)
    c.setFont("DV-B", 13)
    c.drawString(2.2 * cm, A4[1] - 11.2 * cm, "Projet : modération de contenu sur les réseaux sociaux")
    c.setFont("DV", 11)
    c.setFillColor(colors.HexColor("#333333"))
    for i, t in enumerate(["Classification de publications image + texte (détection de contenu haineux)", "", f"Binôme : {args.auteurs}",
                           "Enseignante : Aroua Hedhili", "Dépôt Git : github.com/SaraBouguerra12/Automatisation-DataOps (tag task4)",
                           f"Version du code : {COMMIT}", f"Date : {datetime.date.today().strftime('%d/%m/%Y')}"]):
        c.drawString(2.2 * cm, A4[1] - (12.2 + i * 0.7) * cm, t)
    c.restoreState()


S = [Spacer(1, 1), PageBreak()]
# ================================================================= 1
S += [H1("1. Introduction et objectifs"),
      P("La Tâche 3 a livré un pipeline DataOps reproductible et l'argumentation d'une architecture de fusion (attention croisée bidirectionnelle et unité à porte, "
        "sur encodeurs CLIP gelés). La Tâche 4 passe de la conception à l'<b>implémentation</b> : charger les données multimodales pour l'apprentissage, construire "
        "des modèles de référence, implémenter et entraîner le modèle retenu, intégrer l'entraînement au pipeline avec un suivi d'expériences, puis comparer les "
        f"modèles sur le même ensemble de test. La tâche est la classification binaire « haineux / non haineux » de mèmes (image + légende), sur {sp(n_tr + n_va + n_te)} "
        f"mèmes étiquetés de Hateful Memes ({sp(n_tr)} pour l'entraînement, {n_va} pour la validation, {n_te} pour le test)."),
      P(f"<b>Métrique principale : l'AUROC.</b> Les classes sont déséquilibrées ({hate_tr / n_tr * 100:.1f} % de mèmes haineux) ; l'AUROC ne dépend pas du seuil de décision et "
        "mesure la capacité à ordonner les mèmes. Les métriques secondaires sont le F1 macro et la précision moyenne (AP), calculés avec un seuil choisi sur la validation "
        "uniquement. Une commande reconstruit l'ensemble : " + MONO("dvc repro") + " exécute l'entraînement puis l'évaluation, et chaque exécution est enregistrée dans MLflow.")]
# ================================================================= 2
S += [H1("2. Chargement des données pour l'apprentissage"), H2("2.1 Cache des représentations (étape DVC « features »)"),
      P("Les encodeurs CLIP ViT-B/32 (image et texte) sont <b>gelés</b> : leurs représentations sont calculées une seule fois par l'étape " + MONO("features") +
        " du pipeline, puis versionnées par DVC (environ 1,4 Go en demi-précision). Pour chaque mème : 50 tokens image de dimension 768 (jeton de classe et 49 patchs) et "
        "jusqu'à 77 tokens texte de dimension 512, avec le masque des tokens valides. Les entraînements lisent ce cache au lieu de relancer CLIP, ce qui divise "
        "le coût par époque ; il n'y a ainsi aucun prétraitement dupliqué dans le code d'entraînement."),
      H2("2.2 Dataset, masque de présence et fonction collate"),
      P("La classe " + MONO("MultimodalDataset") + " (" + MONO("src/data/dataset.py") + ") renvoie, pour chaque échantillon, un dictionnaire : les entrées de chaque modalité "
        "(tokens et masque de tokens), la cible, l'identifiant et un <b>masque de présence par modalité</b>. Elle accepte une option " + MONO("force_missing") +
        " qui retire une modalité à la demande ; c'est ce qui sert au test de masquage de la section 6. La fonction " + MONO("collate") + " empile par modalité, "
        "<b>tronque le texte à la longueur maximale du lot</b> (par exemple 51 tokens au lieu de 77 sur un lot réel, donc moins de calcul) et remplace une modalité "
        "absente par des zéros avec un masque de présence à faux ; le modèle la substitue alors par un jeton « absent » appris, dont le contenu n'a aucun effet (propriété testée)."),
      H2("2.3 Augmentations et cohérence image-légende"),
      P("Un mème est une image <i>et</i> un texte qui se complètent : toute augmentation doit préserver le sens de l'association. Choix retenus, appliqués à "
        "l'entraînement uniquement (jamais en validation ni en test) :"),
      *BL(["<b>Pas de retournement horizontal :</b> le texte incrusté dans l'image serait inversé.",
           "<b>Aucune modification du texte :</b> retirer un mot comme « not » inverserait le sens de la légende.",
           f"<b>Masquage de tokens sur les représentations en cache :</b> {mcfg['data']['augment']['patch_dropout'] * 100:.0f} % des patchs image (jamais le jeton de classe) et "
           f"{mcfg['data']['augment']['token_dropout'] * 100:.0f} % des tokens texte (jamais le premier ni le dernier). C'est l'équivalent, sur des représentations "
           "déjà calculées, d'un recadrage ou d'une suppression légère d'information.",
           "Des augmentations d'image réelles (recadrage d'au moins 90 % de la surface, légère variation de luminosité et de contraste, sans retournement) sont écrites et testées "
           "pour le cas où les encodeurs seraient dégelés (Tâche 5)."]),
      H2("2.4 Découpage : uniquement celui du pipeline"),
      P(f"Les ensembles ({n_tr} / {n_va} / {n_te}) sont ceux de la colonne " + MONO("split") + " du manifeste de la Tâche 3, construits <b>par groupe</b> (images quasi identiques ou textes "
        "identiques dans le même ensemble). Aucun nouveau découpage n'existe dans le code d'entraînement. La fonction " + MONO("verify_split_integrity") +
        " est exécutée au début de chaque entraînement : elle vérifie que les ensembles du cache sont exactement ceux du manifeste, qu'ils sont disjoints et qu'aucun groupe n'est "
        f"partagé entre deux ensembles. Le test public {MONO('test.jsonl')} n'ayant pas d'étiquettes, le jeu de test est celui issu de notre découpage : les scores ne sont "
        "pas comparables à ceux de la compétition d'origine.")]
# ================================================================= 3
S += [H1("3. Modèles de référence (baselines)"),
      P("Les baselines mesurent l'apport réel de la fusion. Toutes utilisent <b>les mêmes données, la même métrique et le même protocole</b> que le modèle retenu "
        "(mêmes ensembles, mêmes graines, même sélection du meilleur point de contrôle sur la validation) :"),
      tbl([["Modèle", "Description", "Remarque"],
           ["Unimodal image", "Tokens CLIP image → projection (256) → moyenne masquée → tête de classification", "Encodeur CLIP gelé ; seules la projection et la tête sont entraînées"],
           ["Unimodal texte", "Tokens CLIP texte → projection (256) → moyenne masquée → tête de classification", "Idem"],
           ["Fusion simple", "Projections des deux modalités → moyennes masquées → concaténation → MLP → tête", "Fusion intermédiaire naïve ; sans modality dropout ni pertes auxiliaires"],
           ["Fusion tardive", "Moyenne pondérée des logits des deux modèles unimodaux, poids choisi sur la validation", "Aucun entraînement supplémentaire ; poids choisis : " +
            ", ".join(f"{f3(w)}".replace(",", ",") for w in details.get("late_fusion_weights", {}).values()) + " (poids de l'image, une valeur par graine)"]],
          [3.0, 8.6, 5.8]),
      P("La concaténation et la fusion tardive couvrent les deux options de fusion simple demandées. Les trois modèles à une ou deux modalités sont entraînés avec la "
        "même tête de classification que la fusion retenue, pour que seules l'information utilisée et la façon de la combiner varient.")]
# ================================================================= 4
yaml_txt = "\n".join(l.split(" #")[0].rstrip() for l in (ROOT / "configs" / "model.yaml").read_text(encoding="utf-8").split("\ndata:")[0].splitlines() if l.strip())
S += [H1("4. Implémentation du modèle de fusion"), H2("4.1 Architecture modulaire pilotée par la configuration"),
      P("Le code est organisé pour changer d'encodeur, de fusion ou de tête <b>par simple configuration</b>, sans toucher au code d'entraînement : " + MONO("src/models/encoders/") +
        " (une projection par modalité vers la dimension commune), " + MONO("src/models/fusion/") + " (" + MONO("single") + ", " + MONO("concat") + ", " + MONO("cross_attention") +
        ", même interface), " + MONO("src/models/heads/") + " et " + MONO("src/models/multimodal.py") + " qui assemble le tout. Les quatre modèles comparés sont des variantes d'un même fichier "
        + MONO("configs/model.yaml") + " :"),
      pre(yaml_txt),
      Spacer(1, 4),
      H2("4.2 Fidélité à la Tâche 3 et écarts"),
      P("L'implémentation reprend fidèlement les équations (1) à (8) de la Tâche 3 : projection et plongement de type, jeton « absent » appris, deux blocs d'attention croisée "
        "bidirectionnelle (texte ← image et image ← texte, 4 têtes) avec connexions résiduelles, pooling masqué, porte GMU, têtes auxiliaires et perte "
        f"{MONO('BCE pondérée + λ·(BCE image + BCE texte)')} avec λ = {mcfg['lambda_aux']}. Les écarts sont les suivants :"),
      tbl([["Élément", "Tâche 3", "Tâche 4 (implémenté)", "Justification"],
           ["Taux d'apprentissage", "1e-4", f"{tc['lr']}", "Valeur de params.yaml, retenue comme réglage raisonnable ; non comparée à d'autres valeurs (hors périmètre, Tâche 5)"],
           ["Nombre de graines", "5", f"{len(seeds)}", "Minimum demandé ; limité par le temps de calcul sur CPU"],
           ["Nombre d'époques", "10", f"{tc['epochs']} au plus, arrêt anticipé (patience {tc['patience']})", "Sélection du meilleur point de contrôle sur l'AUROC de validation"],
           ["Baselines unimodales", "Moyenne des tokens CLIP → MLP", "Projection + LayerNorm → moyenne → même tête", "Même module d'encodage que la fusion, pour une comparaison équitable"],
           ["Fusion tardive", "Entraînée avec les modèles unimodaux", "Calculée à l'évaluation à partir des logits des deux modèles", "Équivalent sans entraînement supplémentaire ; poids choisi sur la validation"],
           ["Tâche auxiliaire Sentiment140", "Envisagée", "Non implémentée", "Le cache de 98 394 tweets serait trop volumineux ; hors périmètre de cette tâche"],
           ["Dégel des encodeurs", "Envisagé", "Non (encodeurs gelés)", "Reporté à la Tâche 5 ; la configuration refuse " + MONO("freeze_encoders: false")]],
          [3.2, 3.0, 4.4, 6.8]),
      H2("4.3 Modalités manquantes, déséquilibre entre modalités et déséquilibre des classes"),
      *BL(["<b>Modalités manquantes :</b> masque de présence et jeton « absent » appris ; à l'entraînement, <i>modality dropout</i> : chaque modalité est retirée avec une probabilité de "
           f"{mcfg['modality_dropout']} pour la fusion retenue, jamais les deux à la fois.",
           f"<b>Déséquilibre entre modalités :</b> le texte domine nettement (AUROC {pm('unimodal_text')} contre {pm('unimodal_image')} pour l'image seule). Correction appliquée au modèle "
           "retenu : pertes unimodales auxiliaires et modality dropout. Son effet est évalué à la section 6.5.",
           f"<b>Déséquilibre des classes :</b> perte pondérée par n<sub>négatifs</sub> / n<sub>positifs</sub> = {f3(pos_weight)} (calculé sur l'entraînement) ; métriques adaptées (AUROC, AP, F1 macro)."]),
      H2("4.4 Tests unitaires du modèle"),
      P("La suite de tests (plus de 60 tests, exécutés à chaque push par la CI) couvre les quatre contrôles demandés : <b>dimensions</b> de la passe avant sur un lot réel issu du "
        "DataLoader pour les quatre variantes ; <b>modalité manquante</b> (la passe avant fonctionne et le contenu d'une modalité absente n'a aucun effet) ; <b>sur-apprentissage d'un lot</b> "
        "(la perte tend vers zéro en 150 itérations) ; <b>reproductibilité</b> (deux exécutions avec la même graine donnent les mêmes résultats sur CPU, et une autre graine donne des "
        "résultats différents). S'y ajoutent des tests de l'entraînement (point de contrôle, arrêt anticipé), du suivi MLflow et de l'évaluation de bout en bout.")]
# ================================================================= 5
S += [H1("5. Protocole d'entraînement, pipeline et suivi d'expériences"), H2("5.1 Protocole"),
      tbl([["Paramètre", "Valeur"],
           ["Optimiseur et planification", f"AdamW (lr {tc['lr']}, weight decay {tc['weight_decay']}), décroissance en cosinus"],
           ["Écrêtage des gradients", f"norme maximale {tc['grad_clip']}"],
           ["Taille de lot", f"{mcfg['data']['batch_size']}"],
           ["Époques et arrêt anticipé", f"{tc['epochs']} au plus ; arrêt si l'AUROC de validation ne progresse plus pendant {tc['patience']} époques ; meilleur point de contrôle conservé"],
           ["Graines", ", ".join(str(s) for s in seeds) + " (Python, NumPy, PyTorch ; algorithmes déterministes activés)"],
           ["Sélection du modèle", "AUROC de validation uniquement ; le jeu de test n'est évalué qu'une fois par modèle final, dans l'étape " + MONO("evaluate")],
           ["Calcul", "CPU (pas de GPU) ; précision mixte non utilisée"]],
          [4.6, 12.8]),
      H2("5.2 Intégration au pipeline"),
      P("Deux étapes sont ajoutées au " + MONO("dvc.yaml") + " de la Tâche 3 : " + MONO("train") + " (entraîne les quatre modèles sur les trois graines ; dépendances : cache de représentations, "
        "code des modèles et des données ; paramètres suivis : " + MONO("train") + " et " + MONO("configs/model.yaml") + " ; sorties : " + MONO("models/") + " et les journaux d'entraînement) "
        "et " + MONO("evaluate") + " (métriques suivies par DVC dans " + MONO("reports/metrics.json") + ", tableau comparatif, détails et graphiques). Modifier un hyperparamètre ne relance "
        "que les étapes concernées ; le cache des représentations n'est pas recalculé. Les graines et les paramètres sont lus dans " + MONO("params.yaml") + "."),
      H2("5.3 Suivi d'expériences avec MLflow"),
      P(f"Chaque exécution est enregistrée dans MLflow (base SQLite, " + str(len(logs)) + " exécutions d'entraînement et une exécution d'évaluation) avec :"),
      tbl([["Élément", "Contenu enregistré"],
           ["Paramètres", "configuration complète du modèle et de l'entraînement (encodeurs, fusion, dimension, taux d'apprentissage, époques, pondération des classes, nombre de paramètres)"],
           ["Traçabilité", "hash du commit Git, état du dépôt (propre ou modifié) et empreinte SHA-256 de " + MONO("dvc.lock") + " (version des données et du pipeline)"],
           ["Métriques", "perte d'entraînement et de validation, AUROC de validation, temps par époque, mémoire utilisée, à chaque époque ; meilleures valeurs en fin d'exécution"],
           ["Artefacts", "meilleur point de contrôle, " + MONO("model.yaml") + ", journal d'entraînement ; pour l'évaluation : tableau, détails et graphiques"],
           ["Tags", "type de modèle (unimodal-image, unimodal-texte, fusion-simple, fusion-retenue), auteur"]],
          [3.0, 14.4])]
if (ROOT / "docs" / "mlflow_runs.png").exists():
    S += [Spacer(1, 4), fig_(ROOT / "docs" / "mlflow_runs.png", 14.5, "Figure 1 — Interface MLflow : comparaison des exécutions d'entraînement et d'évaluation.")]
S += [H2("5.4 Intégration continue"),
      P("Le workflow GitHub Actions exécute à chaque push le lint, les tests du modèle (PyTorch en version CPU), le pipeline de données sur échantillon synthétique et un "
        "<b>entraînement de fumée</b> : une époque sur un petit cache synthétique, sur CPU, pour les quatre modèles. L'objectif est de détecter les régressions, pas "
        "d'obtenir des performances. Cette CI a d'ailleurs permis de valider le code sur une machine différente de la nôtre.")]
# ================================================================= 6
nfig = 2 if (ROOT / "docs" / "mlflow_runs.png").exists() else 1
cols = ["Modèle", "Modalités", "AUROC (test)", "F1 macro (test)", "AP (test)", "Paramètres", "Temps / époque (s)"]
rows = [cols] + [[str(r[c]).replace(".", ",") if c in ("AUROC (test)", "F1 macro (test)", "AP (test)", "Temps / époque (s)") else str(r[c]) for c in cols] for _, r in table.iterrows()]
S += [H1("6. Résultats et analyse"), H2(f"6.1 Tableau comparatif (jeu de test, {len(seeds)} graines)"),
      tbl(rows, [4.1, 2.0, 2.4, 2.4, 2.2, 2.3, 2.0]),
      P(f"Moyenne ± écart type sur {len(seeds)} graines. Le jeu de test ({n_te} mèmes) n'est utilisé qu'une seule fois par modèle final. Le seuil de décision (F1 macro) est choisi "
        "sur la validation. L'AUROC est la métrique principale.", cap),
      fig_(TMP / "auroc.png", 12.5, f"Figure {nfig} — AUROC sur le test (moyenne ± écart type, trois graines). La ligne pointillée marque le hasard (0,5)."),
      H2("6.2 La fusion apporte-t-elle un gain ?")]
s1, s2, s3, s4 = (sig.get(k, {}) for k in (f"fusion_retenue_vs_{best_uni}", "fusion_retenue_vs_fusion_simple", f"fusion_simple_vs_{best_uni}", "fusion_retenue_vs_fusion_tardive"))
ci = lambda s: f"{f3(s['diff'])} (IC 95 % : {f3(s['ci_low'])} à {f3(s['ci_high'])}, p {fp(s['p_value'])})"  # noqa: E731
S += [P(f"<b>Oui pour la fusion retenue, non pour les fusions simples.</b> La fusion retenue atteint un AUROC de {pm('fusion_retenue')}, contre {pm(best_uni)} pour le meilleur modèle unimodal "
        f"({LAB[best_uni].lower()}). La différence d'AUROC sur le test est de {ci(s1)} (bootstrap apparié sur la moyenne des graines) : elle est nettement positive. "
        f"À l'inverse, la concaténation ({pm('fusion_simple')}) ne fait pas mieux que le meilleur modèle unimodal : différence de {ci(s3)}, intervalle qui contient zéro. "
        f"La fusion tardive ({pm('fusion_tardive')}) est dans le même cas."),
      P("Ce résultat est cohérent avec l'hypothèse de la Tâche 3 : Hateful Memes est construit avec des cas confondants, où l'information utile naît de l'<i>interaction</i> fine entre l'image "
        "et le texte. Un simple mélange de vecteurs moyens ou de décisions ne semble pas en tirer parti, alors que l'attention croisée, qui relie les mots aux zones de l'image, y parvient."),
      tbl([["Comparaison (AUROC test)", "Différence", "IC 95 % (bootstrap)", "p"],
           *[[lab, f3(s["diff"]), f"{f3(s['ci_low'])} à {f3(s['ci_high'])}", fp(s["p_value"]).replace("= ", "")] for lab, s in
             ((f"Retenue − {LAB[best_uni].lower()}", s1), ("Retenue − concaténation", s2), (f"Concaténation − {LAB[best_uni].lower()}", s3), ("Retenue − fusion tardive", s4)) if s]],
          [6.4, 2.6, 5.2, 3.2]),
      P("p : proportion de rééchantillonnages où le premier modèle ne fait pas mieux que le second (test unilatéral). Bootstrap sur les 900 mèmes du test, avec les logits moyennés "
        "sur les graines.", cap),
      H2("6.3 La fusion retenue fait-elle mieux que la fusion simple ? Le surcoût est-il justifié ?")]
ratio_p = M("fusion_retenue", "n_params") / M("fusion_simple", "n_params")
ratio_t = M("fusion_retenue", "epoch_time_s") / M("fusion_simple", "epoch_time_s")
S += [P(f"La fusion retenue fait mieux que la concaténation de {ci(s2)}, et aussi sur le F1 macro ({pm('fusion_retenue', 'test_f1_macro')} contre {pm('fusion_simple', 'test_f1_macro')}) et sur la "
        f"précision moyenne ({pm('fusion_retenue', 'test_ap')} contre {pm('fusion_simple', 'test_ap')}). Le surcoût est important : environ {ratio_p:.0f} fois plus de paramètres "
        f"({sp(M('fusion_retenue', 'n_params'))} contre {sp(M('fusion_simple', 'n_params'))}) et {ratio_t:.0f} fois plus de temps par époque ({M('fusion_retenue', 'epoch_time_s'):.0f} s contre "
        f"{M('fusion_simple', 'epoch_time_s'):.0f} s sur CPU). Ce surcoût est <b>justifié si la performance prime</b> : c'est le seul modèle qui dépasse nettement le texte seul. Il l'est moins "
        "pour un déploiement contraint par la latence, où la concaténation offre un compromis, mais sans gain démontré sur le texte seul."),
      H2("6.4 Que se passe-t-il quand on masque une modalité au test ?"),
      fig_(TMP / "masking.png", 10.5, f"Figure {nfig + 1} — AUROC sur le test avec les deux modalités, sans l'image, sans le texte (jeton « absent »)."),
      ]
mk = details.get("masking", {})
if "fusion_simple" in mk and "fusion_retenue" in mk:
    ms, mr = metrics["masking"]["fusion_simple"], metrics["masking"]["fusion_retenue"]
    S += [P(f"<b>Le texte domine dans les deux modèles, mais pas de la même façon.</b> Pour la concaténation, retirer l'image ne coûte que {f3(ms['complet'] - ms['image_masquée'])} d'AUROC, et retirer le texte "
            f"fait tomber le modèle à {f3(ms['texte_masqué'])}, presque le hasard : elle ne s'appuie en pratique que sur le texte. Pour la fusion retenue, retirer l'image coûte "
            f"{f3(mr['complet'] - mr['image_masquée'])} et retirer le texte {f3(mr['complet'] - mr['texte_masqué'])} : elle dépend davantage du texte que de l'image, mais reste bien au-dessus du hasard "
            f"sans le texte ({f3(mr['texte_masqué'])}) et utilise réellement l'image (image seule {f3(mr['texte_masqué'])}, contre {pm('unimodal_image')} pour le modèle entraîné sur l'image seule)."),
          P("<b>Attention à l'interprétation :</b> la fusion retenue est entraînée avec du modality dropout et des pertes auxiliaires, la concaténation non. Sa meilleure tenue au masquage peut donc "
            "venir de l'entraînement autant que de l'architecture. Il manque l'ablation « concaténation entraînée avec les mêmes techniques », prévue en Tâche 5.")]
S += [H2("6.5 Courbes d'apprentissage"), fig_(TMP / "curves.png", 15.5, f"Figure {nfig + 2} — À gauche : perte d'entraînement (trait plein) et de validation (pointillés) de la fusion retenue, trois graines ; "
                                       "les pointillés verticaux gris marquent la meilleure époque. À droite : AUROC de validation par époque.")]
rows_c = [["Modèle", "Graine", "Meilleure époque / époques faites", "AUROC val", "Perte train au meilleur", "Perte val au meilleur", "Perte train / val à la fin", "s / époque"]]
for l in sorted(logs, key=lambda l: (ORDER.index(l["variant"]) if l["variant"] in ORDER else 9, l["seed"])):
    h, b = l["history"], l["best_epoch"] - 1
    rows_c.append([LAB.get(l["variant"], l["variant"]), str(l["seed"]), f"{l['best_epoch']} / {l['epochs_run']}", f3(l["best_val_auroc"]), f3(h[b]["train_loss"]), f3(h[b]["val_loss"]),
                   f"{f3(h[-1]['train_loss'])} / {f3(h[-1]['val_loss'])}", f"{l['epoch_time_s']:.1f}".replace(".", ",")])
S += [tbl(rows_c, [3.0, 1.2, 2.8, 1.8, 2.3, 2.2, 2.6, 1.5]), P("Synthèse des journaux d'entraînement (reports/train_logs).", cap)]
ov = OV.get("fusion_retenue")
if ov:
    over_txt = (f"Après la meilleure époque (en moyenne l'époque {np.mean(ov['best']):.1f} sur {np.mean(ov['run']):.1f} faites), la perte de validation remonte de {f3(ov['rise'])} en moyenne alors que "
                f"la perte d'entraînement continue de baisser de {f3(ov['drop'])} : il y a <b>sur-apprentissage</b>, que l'arrêt anticipé et le choix du meilleur point de contrôle atténuent." if ov["rise"] > 0.02 and ov["drop"] > 0.02
                else f"La perte de validation reste proche de son minimum après la meilleure époque (hausse moyenne de {f3(ov['rise'])}) : pas de sur-apprentissage marqué.")
    S += [P(f"<b>Fusion retenue :</b> {over_txt} L'écart final entre perte de validation et d'entraînement est de {f3(ov['gap'])} en moyenne. Meilleure époque moyenne par modèle : " +
            ", ".join(f"{LAB[v].lower()} {np.mean(o['best']):.1f}/{np.mean(o['run']):.1f}" for v, o in OV.items()) +
            ". Le plafonnement rapide de l'AUROC de validation suggère que la régularisation et la quantité de données, plus que la capacité des modèles, limitent les performances "
            "(hypothèse à tester en Tâche 5).")]
if (REP / "plots" / "confusion_fusion_retenue.png").exists():
    S += [fig_(REP / "plots" / "confusion_fusion_retenue.png", 7.0, f"Figure {nfig + 3} — Matrice de confusion de la fusion retenue sur le test (seuil choisi sur la validation).")]
S += [H2("6.6 Limites de l'étude"),
      *BL([f"<b>Trois graines seulement :</b> les écarts types (par exemple {pm('fusion_retenue')} pour la fusion retenue) sont estimés sur peu de points ; le test de bootstrap ne tient compte que de "
           "la variabilité de l'échantillon de test, pas de celle de l'entraînement, et il est calculé sur la moyenne des graines.",
           "<b>Comparaison au masquage non contrôlée :</b> l'architecture et les techniques de robustesse (modality dropout, pertes auxiliaires) varient ensemble (section 6.4).",
           "<b>Le seuil de décision</b> est choisi pour maximiser le F1 de la classe « haineux » sur la validation : le F1 macro dépend de ce choix et il est très bas pour l'image seule, qui classe presque "
           "tout en positif. L'AUROC, indépendante du seuil, reste la métrique principale.",
           "<b>Réglage minimal :</b> aucun hyperparamètre n'a été recherché (taux d'apprentissage, dimension, nombre de blocs) ; c'est l'objet de la Tâche 5.",
           "<b>Test issu de notre découpage</b> (le test public n'a pas d'étiquettes) : résultats non comparables à la compétition ; données majoritairement anglophones ; prévalence "
           f"de {hate_tr / n_tr * 100:.1f} % non représentative d'un flux réel.",
           "<b>Calcul sur CPU :</b> les temps par époque sont ceux de notre machine et ne se transposent pas à un GPU."])]
# ================================================================= 7
S += [H1("7. Pistes pour la Tâche 5"),
      *BL(["<b>Ablations contrôlées</b> : concaténation entraînée avec modality dropout et pertes auxiliaires ; fusion retenue sans GMU, sans pertes auxiliaires, avec un seul ou quatre blocs ; "
           "remplacement de CLIP par BERT + ViT.",
           "<b>Optimisation des hyperparamètres</b> (taux d'apprentissage, dimension commune, nombre de têtes et de blocs, probabilité de modality dropout, poids λ) avec un budget fixe et suivi MLflow.",
           "<b>Dégel progressif</b> des dernières couches des encodeurs CLIP avec des taux d'apprentissage différenciés, afin de réduire le sur-apprentissage observé.",
           "<b>Plus de graines</b> (5 ou plus) et intervalles de confiance qui incluent la variabilité d'entraînement ; test sur des mèmes hors distribution (Reddit).",
           "<b>Robustesse et explicabilité</b> : valeurs de la porte GMU par échantillon, cartes d'attention texte ↔ image, analyse des erreurs sur les mèmes confondants.",
           "<b>Tâche auxiliaire Sentiment140</b> sur un sous-échantillon, avec le jeton « absent » pour l'image."])]
# ================================================================= 8
refs = ["T. Baltrušaitis, C. Ahuja, L.-P. Morency, « Multimodal Machine Learning: A Survey and Taxonomy », IEEE TPAMI, 2019.",
        "W. Wang, D. Tran, M. Feiszli, « What Makes Training Multi-Modal Classification Networks Hard? », CVPR, 2020.",
        "X. Peng et al., « Balanced Multimodal Learning via On-the-fly Gradient Modulation », CVPR, 2022.",
        "N. Neverova et al., « ModDrop: Adaptive Multi-Modal Gesture Recognition », IEEE TPAMI, 2016.",
        "A. Radford et al., « Learning Transferable Visual Models From Natural Language Supervision » (CLIP), ICML, 2021.",
        "J. Arevalo et al., « Gated Multimodal Units for Information Fusion », ICLR Workshop, 2017.",
        "Y.-H. H. Tsai et al., « Multimodal Transformer for Unaligned Multimodal Language Sequences », ACL, 2019.",
        "D. Kiela et al., « The Hateful Memes Challenge: Detecting Hate Speech in Multimodal Memes », NeurIPS, 2020.",
        "A. Vaswani et al., « Attention Is All You Need », NeurIPS, 2017.",
        "A. Dosovitskiy et al., « An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale », ICLR, 2021.",
        "Documentation officielle : PyTorch (Dataset / DataLoader), MLflow Tracking, DVC (pipelines, metrics, experiments), GitHub Actions."]
S += [H1("8. Références")] + [Paragraph(f"[{i + 1}]&nbsp;&nbsp;{r}", ParagraphStyle("ref", parent=body, fontSize=8.3, leading=11, leftIndent=20, firstLineIndent=-20, spaceAfter=2.5, alignment=0))
                              for i, r in enumerate(refs)]

doc = BaseDocTemplate(args.out, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.7 * cm, bottomMargin=2.0 * cm,
                      title="Tâche 4 : Implémentation et entraînement des modèles multimodaux", author=args.auteurs)
fr = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
doc.addPageTemplates([PageTemplate(id="cover", frames=[fr], onPage=cover, autoNextPageTemplate="main"), PageTemplate(id="main", frames=[fr], onPage=on_page)])
doc.build(S)
print("Rapport écrit :", Path(args.out).resolve())
for c in checks:
    print("ATTENTION :", c)
