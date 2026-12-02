from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).parent
DATA = ROOT / "data"
AGENTS = sorted(p.name for p in (DATA / "train").iterdir() if p.is_dir())
SIZE = 32


def load(dossier):
    X = []
    y = []
    for label, agent in enumerate(AGENTS):
        for f in sorted((dossier / agent).glob("*.png")):
            img = Image.open(f).convert("RGB").resize((SIZE, SIZE))
            X.append(np.asarray(img).transpose(2, 0, 1).flatten())
            y.append(label)
    return np.array(X) / 255.0, np.array(y)


X_train, y_train = load(DATA / "train")
X_val, y_val = load(DATA / "val")
X_test, y_test = load(DATA / "test")

canaux = X_train.reshape(len(X_train), 3, -1)
mean = np.repeat(canaux.mean(axis=(0, 2)), SIZE * SIZE)
std = np.repeat(canaux.std(axis=(0, 2)), SIZE * SIZE)
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std
print("mean RGB:", mean[::SIZE * SIZE].round(3), "std RGB:", std[::SIZE * SIZE].round(3))

print("train:", X_train.shape, "val:", X_val.shape, "test:", X_test.shape)

train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train))
val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val))
test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test))

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32)
test_loader = DataLoader(test_ds, batch_size=32)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(3 * SIZE * SIZE, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, len(AGENTS))
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.dropout(self.relu(self.fc2(x)))
        x = self.fc3(x)
        return x


torch.manual_seed(42)
model = MLP()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
writer = SummaryWriter(str(ROOT / "runs" / "mlp"))

epochs = 20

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
torch.save(model.state_dict(), ROOT / "mlp.pth")
