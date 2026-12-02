from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).parent
DATA = ROOT / "data"
AGENTS = sorted(p.name for p in (DATA / "train").iterdir() if p.is_dir())
SIZE = 32
AUGMENT = True
PAD = 4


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
print("mean RGB:", mean.ravel().round(3), "std RGB:", std.ravel().round(3))

print("train:", X_train.shape, "val:", X_val.shape, "test:", X_test.shape)

train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train))
val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val))
test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test))

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32)
test_loader = DataLoader(test_ds, batch_size=32)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * (SIZE // 4) * (SIZE // 4), 256)
        self.fc2 = nn.Linear(256, len(AGENTS))

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.dropout(x.flatten(1))
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


torch.manual_seed(42)
model = CNN()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
writer = SummaryWriter(str(ROOT / "runs" / f"cnn_{SIZE}{'_aug' if AUGMENT else ''}"))

epochs = 20


def augment(xb):
    flip = torch.rand(xb.size(0)) < 0.5
    xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
    xb = F.pad(xb, (PAD, PAD, PAD, PAD), mode="reflect")
    crops = []
    for img in xb:
        i, j = torch.randint(0, 2 * PAD + 1, (2,))
        crops.append(img[:, i:i + SIZE, j:j + SIZE])
    return torch.stack(crops)


def evaluate(loader):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb)
            loss = criterion(out, yb)
            total_loss += loss.item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            total += xb.size(0)
    return total_loss / total, correct / total


for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for xb, yb in train_loader:
        if AUGMENT:
            xb = augment(xb)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
        correct += (out.argmax(1) == yb).sum().item()
        total += xb.size(0)

    train_loss = total_loss / total
    train_acc = correct / total
    val_loss, val_acc = evaluate(val_loader)

    writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
    writer.add_scalars("acc", {"train": train_acc, "val": val_acc}, epoch)

    print(f"epoch {epoch+1}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f}")

# Le test n'est évalué qu'une fois, après l'entraînement, pour ne pas influencer les choix
test_loss, test_acc = evaluate(test_loader)
print("test final -> loss:", round(test_loss, 4), "acc:", round(test_acc, 4))

writer.close()
torch.save(model.state_dict(), ROOT / "cnn.pth")
