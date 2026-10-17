import csv
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from normalize import normalize

torch.manual_seed(0)
random.seed(0)

# ---------- Load data ----------
rows = list(csv.reader(open("landmarks.csv")))[1:]
labels = sorted(set(r[0] for r in rows))
label_to_id = {lab: i for i, lab in enumerate(labels)}

X = torch.tensor(
    [normalize([(float(r[i]), float(r[i + 1])) for i in range(1, 43, 2)]) for r in rows],
    dtype=torch.float32,
)
y = torch.tensor([label_to_id[r[0]] for r in rows])

# ---------- Split into train and test (80/20) ----------
idx = list(range(len(X)))
random.shuffle(idx)
cut = int(0.8 * len(idx))
train_idx, test_idx = idx[:cut], idx[cut:]
X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

# ---------- Model ----------
model = nn.Sequential(
    nn.Linear(42, 64),
    nn.ReLU(),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, len(labels)),
)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# ---------- Train ----------
EPOCHS = 200
for epoch in range(EPOCHS):
    model.train()
    loss = F.cross_entropy(model(X_train), y_train)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if (epoch + 1) % 50 == 0:
        print(f"epoch {epoch + 1}/{EPOCHS}  loss {loss.item():.4f}")

# ---------- Evaluate ----------
model.eval()
with torch.no_grad():
    train_acc = (model(X_train).argmax(1) == y_train).float().mean().item()
    test_acc = (model(X_test).argmax(1) == y_test).float().mean().item()

print(f"\nTrain accuracy: {train_acc:.3f}")
print(f"Test accuracy:  {test_acc:.3f}")
print(f"Labels: {labels}")

torch.save({"model": model.state_dict(), "labels": labels}, "sign_model.pt")
print("Saved sign_model.pt")