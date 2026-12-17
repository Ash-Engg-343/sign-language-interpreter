# Run from the project folder, after train.py has created sign_model.pt.
# Converts the trained PyTorch weights into a JSON file the website can load.
import json
import os
import torch

ckpt = torch.load("sign_model.pt", weights_only=False)
sd = ckpt["model"]
labels = ckpt["labels"]

layers = []
for idx in ("0", "2", "4"):                       # the three Linear layers in train.py
    layers.append({
        "W": sd[f"{idx}.weight"].tolist(),        # shape (out, in), same as the Python model
        "b": sd[f"{idx}.bias"].tolist(),
    })

os.makedirs("docs", exist_ok=True)
with open("docs/weights.json", "w") as f:
    json.dump({"labels": labels, "layers": layers}, f)

print("Wrote docs/weights.json for labels:", labels)