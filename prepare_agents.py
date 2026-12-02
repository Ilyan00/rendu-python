import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from PIL import Image

AGENTS = ['astra', 'breach', 'brimstone', 'chamber', 'clove', 'cypher', 'fade', 'fenix', 'gekko', 'iso',
          'jett', 'kayo', 'killjoy', 'neon', 'omen', 'raze', 'reyna', 'sage', 'skye', 'sova',
          'tejo', 'veto', 'viper', 'vyse', 'waylay', 'yoru']
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
ZOOM = 2.0

source = Path(sys.argv[1])
data = Path(__file__).parent / "data"

groupes = defaultdict(list)
for label_file in sorted(source.glob("*/labels/*.txt")):
    image = label_file.parent.parent / "images" / (label_file.stem + ".jpg")
    groupes[label_file.read_text().strip()].append((image, label_file))

cles = sorted(groupes)
random.seed(SEED)
random.shuffle(cles)
n_train = round(len(cles) * RATIOS["train"])
n_val = round(len(cles) * RATIOS["val"])
splits = {"train": cles[:n_train], "val": cles[n_train:n_train + n_val], "test": cles[n_train + n_val:]}

if data.exists():
    shutil.rmtree(data)

for split, cles_split in splits.items():
    compte = 0
    for cle in cles_split:
        variantes = groupes[cle]
        if split != "train":
            variantes = variantes[:1]
        for image, label_file in variantes:
            img = Image.open(image).convert("RGB")
            W, H = img.size
            for i, ligne in enumerate(label_file.read_text().split("\n")):
                if not ligne.strip():
                    continue
                classe, x, y, w, h = ligne.split()
                x, y, w, h = float(x) * W, float(y) * H, float(w) * W, float(h) * H
                icone = max(w, h)
                cote = icone * ZOOM
                marge = (cote - icone) / 2
                cx = x + random.uniform(-marge, marge)
                cy = y + random.uniform(-marge, marge)
                cx = min(max(cx, cote / 2), W - cote / 2)
                cy = min(max(cy, cote / 2), H - cote / 2)
                box = (round(cx - cote / 2), round(cy - cote / 2), round(cx + cote / 2), round(cy + cote / 2))
                dossier = data / split / AGENTS[int(classe)].upper()
                dossier.mkdir(parents=True, exist_ok=True)
                img.crop(box).save(dossier / f"{image.stem[:60]}_{i}.png")
                compte += 1
    print(f"{split:5s} {len(cles_split):3d} images sources -> {compte:4d} icônes")
