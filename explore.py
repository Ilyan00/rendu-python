import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
DATA = ROOT / "data"
SPLITS = ["train", "val", "test"]
AGENTS = sorted(p.name for p in (DATA / "train").iterdir() if p.is_dir())

images = []
for split in SPLITS:
    for agent in AGENTS:
        for f in sorted((DATA / split / agent).glob("*.png")):
            images.append({"split": split, "agent": agent, "fichier": f})

print(f"{len(images)} images, {len(AGENTS)} classes")

# --- Répartition des classes ---
compte = {s: Counter(im["agent"] for im in images if im["split"] == s) for s in SPLITS}
print("\nRépartition par split :")
for s in SPLITS:
    total = sum(compte[s].values())
    print(f"  {s:5s} {total:5d} images ({total / len(images):.0%})")

train = compte["train"]
print(f"\nTrain : min {min(train.values())} ({min(train, key=train.get)}), "
      f"max {max(train.values())} ({max(train, key=train.get)}), "
      f"ratio {max(train.values()) / min(train.values()):.1f}")
print("Classes avec moins de 5 images en test :",
      [a for a in AGENTS if compte["test"][a] < 5])

fig, ax = plt.subplots(figsize=(13, 5))
ordre = sorted(AGENTS, key=lambda a: -train[a])
bas = np.zeros(len(ordre))
for s, couleur in zip(SPLITS, ["tab:blue", "tab:orange", "tab:green"]):
    valeurs = np.array([compte[s][a] for a in ordre])
    ax.bar(ordre, valeurs, bottom=bas, label=s, color=couleur)
    bas += valeurs
ax.set_xticks(range(len(ordre)), ordre, rotation=60, ha="right", fontsize=8)
ax.set_ylabel("Nombre d'images")
ax.set_title("Répartition des classes par split")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "explore_classes.png", dpi=150)
plt.close(fig)

# --- Tailles des images ---
tailles = Counter()
for im in images:
    im["taille"] = Image.open(im["fichier"]).size
    tailles[im["taille"]] += 1
carrees = sum(n for (w, h), n in tailles.items() if w == h)
cotes = [im["taille"][0] for im in images]
print(f"\nTailles : {len(tailles)} tailles différentes, {carrees}/{len(images)} images carrées")
print(f"  côté min {min(cotes)}, max {max(cotes)}, moyenne {np.mean(cotes):.1f}")
print("  plus fréquentes :", tailles.most_common(5))

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(cotes, bins=range(min(cotes), max(cotes) + 2), color="tab:blue")
ax.axvline(32, color="red", ls="--", label="taille d'entrée du modèle (32 px)")
ax.set_xlabel("Côté de l'image (px)")
ax.set_ylabel("Nombre d'images")
ax.set_title("Distribution des tailles d'images")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "explore_tailles.png", dpi=150)
plt.close(fig)

# --- Noms de fichiers ---
# Format Roboflow : <nom d'origine>_jpg.rf.<hash>_<index de la boîte>.png
noms_origine = Counter(re.sub(r"_jpg\.rf\..*", "", im["fichier"].name) for im in images)
print(f"\nNoms de fichiers : seulement {len(noms_origine)} noms d'origine différents pour {len(images)} images")
print("  plus fréquents :", noms_origine.most_common(5))

# --- Doublons exacts (même pixels) ---
# Roboflow génère plusieurs variantes d'une même frame, on vérifie qu'aucune ne traverse les splits.
par_hash = defaultdict(list)
for im in images:
    pixels = np.asarray(Image.open(im["fichier"]).convert("RGB"))
    par_hash[hashlib.md5(pixels.tobytes()).hexdigest()].append(im)
doublons = [g for g in par_hash.values() if len(g) > 1]
inter_splits = [g for g in doublons if len({im["split"] for im in g}) > 1]
print(f"\nDoublons exacts : {len(doublons)} groupes ({sum(len(g) for g in doublons)} images), "
      f"dont {len(inter_splits)} entre deux splits différents")

# --- Exemples par classe ---
rng = np.random.default_rng(0)
n_exemples = 6
fig, axes = plt.subplots(len(AGENTS), n_exemples, figsize=(n_exemples * 1.1, len(AGENTS) * 1.15))
for i, agent in enumerate(AGENTS):
    fichiers = [im["fichier"] for im in images if im["agent"] == agent and im["split"] == "train"]
    for j, f in enumerate(rng.choice(fichiers, n_exemples, replace=False)):
        axes[i, j].imshow(Image.open(f).convert("RGB"))
        axes[i, j].set_xticks([])
        axes[i, j].set_yticks([])
    axes[i, 0].set_ylabel(agent, rotation=0, ha="right", va="center", fontsize=8)
fig.suptitle("Exemples d'images d'entraînement par classe", fontsize=11)
fig.tight_layout()
fig.savefig(ROOT / "explore_exemples.png", dpi=120)
plt.close(fig)

print("\nFigures : explore_classes.png, explore_tailles.png, explore_exemples.png")
