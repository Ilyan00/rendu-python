import copy
import csv
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.models import resnet18, ResNet18_Weights

import figures

ROOT = Path(__file__).parent
DATA = ROOT / "data"
AGENTS = sorted(p.name for p in (DATA / "train").iterdir() if p.is_dir())
SIZE = 32
PAD = 4
EPOCHS = 20
SEEDS = [0, 1, 2]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load(dossier):
    X = []
    y = []
    for label, agent in enumerate(AGENTS):
        for f in sorted((dossier / agent).glob("*.png")):
            img = Image.open(f).convert("RGB").resize((SIZE, SIZE))
            X.append(np.asarray(img).transpose(2, 0, 1))
            y.append(label)
    return np.array(X) / 255.0, np.array(y)


X_train, y_train = load(DATA / "train")
X_val, y_val = load(DATA / "val")
X_test, y_test = load(DATA / "test")

mean = X_train.mean(axis=(0, 2, 3), keepdims=True)
std = X_train.std(axis=(0, 2, 3), keepdims=True)
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std


def dataset(X, y):
    return TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y))


train_ds, val_ds, test_ds = dataset(X_train, y_train), dataset(X_val, y_val), dataset(X_test, y_test)
val_loader = DataLoader(val_ds, batch_size=256)
test_loader = DataLoader(test_ds, batch_size=256)


def augment(xb):
    flip = torch.rand(xb.size(0), device=xb.device) < 0.5
    xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
    xb = F.pad(xb, (PAD, PAD, PAD, PAD), mode="reflect")
    crops = []
    for img in xb:
        i, j = torch.randint(0, 2 * PAD + 1, (2,)).tolist()
        crops.append(img[:, i:i + SIZE, j:j + SIZE])
    return torch.stack(crops)


class MLP(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * SIZE * SIZE, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, len(AGENTS)),
        )

    def forward(self, x):
        return self.net(x)


class CNN2(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(64 * (SIZE // 4) ** 2, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, len(AGENTS)),
        )

    def forward(self, x):
        return self.net(x)


def bloc_conv(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                         nn.ReLU(), nn.MaxPool2d(2))


class CNN3BN(nn.Module):

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(bloc_conv(3, 32), bloc_conv(32, 64), bloc_conv(64, 128))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.5),
            nn.Linear(128 * (SIZE // 8) ** 2, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, len(AGENTS)),
        )

    def forward(self, x):
        return self.head(self.features(x))


class CNN3GAP(nn.Module):

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(bloc_conv(3, 32), bloc_conv(32, 64), bloc_conv(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(128, len(AGENTS)))

    def forward(self, x):
        return self.head(self.features(x))


class BlocResiduel(nn.Module):
    def __init__(self, c_in, c_out, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.raccourci = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.raccourci = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                                           nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.raccourci(x))


class MiniResNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            BlocResiduel(32, 32, 1),
            BlocResiduel(32, 64, 2),
            BlocResiduel(64, 128, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(128, len(AGENTS)),
        )

    def forward(self, x):
        return self.net(x)


class ResNet18(nn.Module):

    TAILLE_ENTREE = 64

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        poids = None if mode == "scratch" else ResNet18_Weights.IMAGENET1K_V1
        self.net = resnet18(weights=poids)
        self.net.fc = nn.Linear(self.net.fc.in_features, len(AGENTS))
        if mode == "gele":
            for nom, p in self.net.named_parameters():
                p.requires_grad = nom.startswith("fc.")

    def train(self, actif=True):
        super().train(actif)
        if self.mode == "gele":
            for m in self.net.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def groupes_optim(self, lr):
        if self.mode != "finetune":
            return [p for p in self.parameters() if p.requires_grad]
        tete = list(self.net.fc.parameters())
        backbone = [p for n, p in self.net.named_parameters() if not n.startswith("fc.")]
        return [{"params": backbone, "lr": lr / 10}, {"params": tete, "lr": lr}]

    def forward(self, x):
        x = F.interpolate(x, size=self.TAILLE_ENTREE, mode="bilinear", align_corners=False)
        return self.net(x)


ARCHIS = {
    "A_mlp": MLP,
    "B_cnn2": CNN2,
    "C_cnn3_bn": CNN3BN,
    "D_cnn3_gap": CNN3GAP,
    "E_mini_resnet": MiniResNet,
    "F1_resnet18_gele": lambda: ResNet18("gele"),
    "F2_resnet18_finetune": lambda: ResNet18("finetune"),
    "F3_resnet18_scratch": lambda: ResNet18("scratch"),
}
LR = 0.001


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            out = model(xb)
            total_loss += criterion(out, yb).item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            total += xb.size(0)
    return total_loss / total, correct / total


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def temps_inference_ms(model):
    model.eval()
    with torch.no_grad():
        xb = test_ds.tensors[0][:256].to(DEVICE)
        model(xb)
        sync()
        debut = time.perf_counter()
        for xb, _ in test_loader:
            model(xb.to(DEVICE))
        sync()
    return (time.perf_counter() - debut) / len(test_ds) * 1000


def predictions(model, loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(DEVICE)).argmax(1).cpu())
    return torch.cat(preds).numpy()


def figure_confusion(y_vrai, y_pred, titre):
    n = len(AGENTS)
    mat = np.zeros((n, n))
    np.add.at(mat, (y_vrai, y_pred), 1)
    effectifs = mat.sum(1)
    mat = mat / np.maximum(effectifs, 1)[:, None]
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), AGENTS, rotation=90, fontsize=8)
    ax.set_yticks(range(n), [f"{a} ({int(e)})" for a, e in zip(AGENTS, effectifs)], fontsize=8)
    for i in range(n):
        for j in range(n):
            if mat[i, j] >= 0.05:
                ax.text(j, i, f"{mat[i, j] * 100:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if mat[i, j] > 0.5 else "black")
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Vrai (effectif test)")
    ax.set_title(titre)
    fig.tight_layout()
    return fig


def run(nom, Archi, seed):
    torch.manual_seed(seed)
    model = Archi().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    groupes = model.groupes_optim(LR) if hasattr(model, "groupes_optim") else model.parameters()
    optimizer = torch.optim.AdamW(groupes, lr=LR)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    writer = SummaryWriter(str(ROOT / "runs" / "bench" / f"{nom}_s{seed}"))

    meilleure_val, meilleur_etat, meilleure_epoch = -1, None, 0
    debut = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for xb, yb in train_loader:
            xb, yb = augment(xb.to(DEVICE)), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            total += xb.size(0)

        val_loss, val_acc = evaluate(model, val_loader, criterion)
        writer.add_scalar("loss/train", total_loss / total, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("acc/train", correct / total, epoch)
        writer.add_scalar("acc/val", val_acc, epoch)
        if val_acc > meilleure_val:
            meilleure_val, meilleure_epoch = val_acc, epoch + 1
            meilleur_etat = copy.deepcopy(model.state_dict())
    sync()
    duree = time.perf_counter() - debut

    model.load_state_dict(meilleur_etat)
    test_loss, test_acc = evaluate(model, test_loader, criterion)
    resultat = {
        "archi": nom, "seed": seed, "params": sum(p.numel() for p in model.parameters()),
        "params_entraines": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best_epoch": meilleure_epoch, "val_acc": meilleure_val, "test_acc": test_acc,
        "test_loss": test_loss, "train_s": duree, "infer_ms": temps_inference_ms(model),
    }

    writer.add_hparams(
        {"archi": nom, "seed": seed, "params": resultat["params"],
         "params_entraines": resultat["params_entraines"]},
        {f"hparam/{cle}": resultat[cle] for cle in ["val_acc", "test_acc", "test_loss", "train_s", "infer_ms"]},
        run_name=".",
    )
    if seed == SEEDS[0]:
        fig = figure_confusion(y_test, predictions(model, test_loader),
                               f"{figures.LIBELLES[nom]} — test, seed {seed}")
        writer.add_figure("confusion_test", fig)
    writer.close()

    print(f"{nom:20s} seed {seed} | val {meilleure_val:.4f} (ep {meilleure_epoch:2d}) | "
          f"test {test_acc:.4f} loss {test_loss:.4f} | {duree:5.0f}s", flush=True)
    return resultat, model.cpu()


def log_embedding(nom, model):
    model = model.to(DEVICE).eval()
    derniere_lineaire = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    features = []
    hook = derniere_lineaire.register_forward_hook(lambda m, entree, sortie: features.append(entree[0].cpu()))
    with torch.no_grad():
        for xb, _ in test_loader:
            model(xb.to(DEVICE))
    hook.remove()
    vignettes = torch.tensor(X_test * std + mean, dtype=torch.float32).clamp(0, 1)
    writer = SummaryWriter(str(ROOT / "runs" / "bench" / f"embedding_{nom}"))
    writer.add_embedding(torch.cat(features), metadata=[AGENTS[i] for i in y_test], label_img=vignettes,
                         tag=nom)
    writer.close()


print(f"device: {DEVICE} | train {len(train_ds)} val {len(val_ds)} test {len(test_ds)}", flush=True)
shutil.rmtree(ROOT / "runs" / "bench", ignore_errors=True)
resultats, meilleurs_modeles = [], {}
for nom, Archi in ARCHIS.items():
    for seed in SEEDS:
        resultat, model = run(nom, Archi, seed)
        resultats.append(resultat)
        if nom not in meilleurs_modeles or resultat["val_acc"] > meilleurs_modeles[nom][0]:
            meilleurs_modeles[nom] = (resultat["val_acc"], model)

with open(ROOT / "bench_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=resultats[0].keys())
    w.writeheader()
    w.writerows(resultats)

resume = []
for nom in ARCHIS:
    r = [x for x in resultats if x["archi"] == nom]
    agg = {"archi": nom, "params": r[0]["params"], "params_entraines": r[0]["params_entraines"]}
    for cle in ["val_acc", "test_acc", "test_loss", "train_s", "infer_ms"]:
        valeurs = np.array([x[cle] for x in r])
        agg[cle] = (valeurs.mean(), valeurs.std())
    resume.append(agg)

print("\n| Archi | Params (entraînés) | Val acc | Test acc | Test loss | Train (s) | Inférence (ms/img) |")
print("|---|---|---|---|---|---|---|")
for a in resume:
    print(f"| {figures.LIBELLES[a['archi']]} | {a['params']:,} ({a['params_entraines']:,}) | "
          f"{a['val_acc'][0]*100:.1f} ± {a['val_acc'][1]*100:.1f} % | "
          f"{a['test_acc'][0]*100:.1f} ± {a['test_acc'][1]*100:.1f} % | {a['test_loss'][0]:.3f} | "
          f"{a['train_s'][0]:.0f} | {a['infer_ms'][0]:.3f} |")

meilleure = max(resume, key=lambda a: a["val_acc"][0])["archi"]
for nom in dict.fromkeys(["A_mlp", meilleure]):
    log_embedding(nom, meilleurs_modeles[nom][1])
print(f"\nembeddings TensorBoard : A_mlp et {meilleure}")

figures.main()
