import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).parent
RUNS = ROOT / "runs" / "bench"

LIBELLES = {
    "A_mlp": "A · MLP (sans convolution)",
    "B_cnn2": "B · CNN 2 conv (cnn.py actuel)",
    "C_cnn3_bn": "C · CNN 3 conv + BatchNorm",
    "D_cnn3_gap": "D · CNN 3 conv + BatchNorm + GAP",
    "E_mini_resnet": "E · Mini-ResNet (blocs résiduels)",
    "F1_resnet18_gele": "F1 · ResNet18 ImageNet gelé",
    "F2_resnet18_finetune": "F2 · ResNet18 ImageNet fine-tuné",
    "F3_resnet18_scratch": "F3 · ResNet18 from scratch (témoin)",
}
COULEURS = dict(zip(LIBELLES, plt.cm.tab10.colors))


def charger_courbes():
    courbes = defaultdict(lambda: defaultdict(list))
    for dossier in sorted(RUNS.glob("*_s[0-9]*")):
        archi = dossier.name.rsplit("_s", 1)[0]
        ea = EventAccumulator(str(dossier))
        ea.Reload()
        for tag in ["loss/train", "loss/val", "acc/train", "acc/val"]:
            courbes[archi][tag].append([e.value for e in ea.Scalars(tag)])
    return {a: {t: np.array(v) for t, v in tags.items()} for a, tags in courbes.items()}


def figure_courbes(courbes, archis, panneaux, titre, fichier):
    fig, axes = plt.subplots(1 if len(panneaux) == 2 else 2, 2, figsize=(13, 4.8 if len(panneaux) == 2 else 8.5),
                             sharex=True, squeeze=False)
    for ax, (tag, nom_panneau) in zip(axes.flat, panneaux):
        echelle = 100 if tag.startswith("acc") else 1
        for archi in archis:
            c = courbes[archi][tag] * echelle
            epochs = np.arange(1, c.shape[1] + 1)
            m, s = c.mean(0), c.std(0)
            ax.plot(epochs, m, color=COULEURS[archi], label=LIBELLES[archi], lw=2)
            ax.fill_between(epochs, m - s, m + s, color=COULEURS[archi], alpha=0.2)
        ax.set_title(nom_panneau)
        ax.grid(alpha=0.3)
        ax.set_xticks(range(0, 21, 5))
    for ax in axes[-1]:
        ax.set_xlabel("Epoch")
    axes.flat[0].legend(fontsize=9)
    n_seeds = courbes[archis[0]]["acc/val"].shape[0]
    fig.suptitle(f"{titre} — moyenne ± écart-type sur {n_seeds} seeds", fontsize=13)
    fig.tight_layout()
    fig.savefig(ROOT / fichier, dpi=150)
    plt.close(fig)


def figure_params():
    lignes = list(csv.DictReader(open(ROOT / "bench_results.csv")))
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for archi in LIBELLES:
        r = [l for l in lignes if l["archi"] == archi]
        if not r:
            continue
        acc = np.array([float(l["test_acc"]) for l in r]) * 100
        ax.errorbar(int(r[0]["params"]), acc.mean(), yerr=acc.std(), fmt="o", capsize=4, markersize=8,
                    color=COULEURS[archi], label=LIBELLES[archi])
    ax.set_xscale("log")
    ax.set_xlabel("Nombre de paramètres (échelle log)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Précision en test vs taille du modèle (checkpoint de meilleure val)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "bench_params.png", dpi=150)
    plt.close(fig)


def main():
    courbes = charger_courbes()
    quatre_panneaux = [("loss/train", "Loss — train"), ("loss/val", "Loss — validation"),
                       ("acc/train", "Accuracy — train (%)"), ("acc/val", "Accuracy — validation (%)")]
    figure_courbes(courbes, ["A_mlp", "B_cnn2", "C_cnn3_bn", "D_cnn3_gap", "E_mini_resnet"],
                   quatre_panneaux, "Choix de l'architecture", "bench_archis.png")
    figure_courbes(courbes, ["E_mini_resnet", "F1_resnet18_gele", "F2_resnet18_finetune", "F3_resnet18_scratch"],
                   [("loss/val", "Loss — validation"), ("acc/val", "Accuracy — validation (%)")],
                   "Transfer learning ImageNet vs Mini-ResNet", "bench_transfer.png")
    figure_params()


if __name__ == "__main__":
    main()
