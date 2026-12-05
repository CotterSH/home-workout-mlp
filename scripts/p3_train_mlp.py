"""Train the course baseline and retain the best validation epoch."""
import csv

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.p2_create_dataset import DATASET, LENGTH
from utils.clips import ROOT, CLASSES

MODEL = ROOT / "checkpoints" / "best_mlp.pth"
RESULTS = ROOT / "results"


class ActionMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(LENGTH * 99, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, len(CLASSES)),
        )

    def forward(self, x):
        return self.network(x)


def tensors(part):
    return tuple(torch.from_numpy(np.load(DATASET / f"{k}_{part}.npy")) for k in ("X", "y"))


def train():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = ActionMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    train_loader = DataLoader(TensorDataset(*tensors("train")), batch_size=16, shuffle=True)
    val_x, val_y = tensors("val")
    best_accuracy = -1
    MODEL.parent.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "learning_curve.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, 31):
            model.train()
            loss_sum, correct = 0.0, 0
            for x, y in train_loader:
                optimizer.zero_grad()
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
            model.eval()
            with torch.no_grad():
                val_logits = model(val_x)
                val_loss = criterion(val_logits, val_y).item()
                accuracy = (val_logits.argmax(1) == val_y).sum().item() / len(val_y)
            n = len(train_loader.dataset)
            writer.writerow([epoch, loss_sum / n, correct / n, val_loss, accuracy])
            if accuracy > best_accuracy:
                best_accuracy, best_epoch = accuracy, epoch
                torch.save(model.state_dict(), MODEL)
    print(f"Selected epoch {best_epoch}, validation accuracy {best_accuracy:.1%} (windows)")


if __name__ == "__main__":
    train()
