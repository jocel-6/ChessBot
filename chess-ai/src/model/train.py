"""actually trains the neural network, adjusting weights, etc.
output: models/best.pt (saved weights)"""

import os
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

from src.model.net import ChessValueCNN


# CONFIG with hyperparameters
DATA_NPZ = "data/processed/chess_positions.npz"

OUT_DIR = "models"
BEST_PATH = os.path.join(OUT_DIR, "best.pt")

BATCH_SIZE = 512
EPOCHS = 8
LR = 1e-3
WEIGHT_DECAY = 1e-4
VAL_FRAC = 0.05        # 5% validation split
SEED = 0
NUM_WORKERS = 2

PLY_OPENING_CUTOFF = 12   # before ply 12 (first ~6 full moves)
PLY_MID_CUTOFF = 30       # after ply 30, more midgame-ish
W_OPENING = 0.25          # downweight noisy early labels
W_MID = 1.00              # normal
W_LATE = 1.50             # upweight later positions (usually more informative)


class ChessNPZDataset(Dataset):
    # loads (X, y) from npz file
    # need Dataset because DataLoader relies on it to fetch examples

    def __init__(self, npz_path: str):
        data = np.load(npz_path)
        self.X = data["X"]
        self.y = data["y"]

        # ply[i] tells you how early/late that position is within its game.
        self.ply = data["ply"]

    def __len__(self) -> int:
        # return how many examples there are
        return self.X.shape[0]

    def __getitem__(self, idx):
        # convert uint8 0/1 planes to float32 for NN
        # returns one training example
        # DataLoader calls this many times and stacks results into batches
        x = torch.from_numpy(self.X[idx]).float()
        y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        p = torch.tensor(int(self.ply[idx]), dtype=torch.long)

        return x, y, p


def set_seed(seed: int):
    # makes random operations like shuffling and splitting reproducible
    torch.manual_seed(seed)
    np.random.seed(seed)


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1) # chooses index of biggest logit in each row
    return (preds == y).float().mean().item()


#  function to compute weights from ply
def ply_weights(p: torch.Tensor) -> torch.Tensor:
    """
    We return a tensor w of shape (B,), where w[i] is how much that example's
    loss should matter.
    """
    # Start with all ones (normal weight)
    w = torch.ones_like(p, dtype=torch.float32)

    # Use boolean masks to assign weights
    w[p < PLY_OPENING_CUTOFF] = W_OPENING
    w[(p >= PLY_OPENING_CUTOFF) & (p < PLY_MID_CUTOFF)] = W_MID
    w[p >= PLY_MID_CUTOFF] = W_LATE

    return w


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for x, y, p in loader:
        # move tensors to same device as model, like if device="cuda", it moves it to GPU
        x = x.to(device)
        y = y.to(device)
        p = p.to(device) 

        optimizer.zero_grad() # clears old gradients to prevent accumulation
        logits = model(x) # forward pass

        # criterion returns per-example losses (shape (B,))
        # because we will multiply by ply weights.
        per_ex_loss = criterion(logits, y)

        #compute per-example weights from ply
        w = ply_weights(p).to(device)

        # weighted mean loss
        # (per_ex_loss * w) still has shape (B,)
        # .mean() makes it a scalar for backprop
        loss = (per_ex_loss * w).mean()

        loss.backward() # back prop
        optimizer.step() # uses AdamW update rule to apply gradients

        total_loss += loss.item()
        total_acc += accuracy_from_logits(logits, y)
        n_batches += 1

    return total_loss / n_batches, total_acc / n_batches


@torch.no_grad() # turns off autograd to save memory, when validating we are not trying to update weights, we are tracking accuracy
def eval_one_epoch(model, loader, criterion, device):
    # same as training but without gradient computation

    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for x, y, p in loader:
        x = x.to(device)
        y = y.to(device)
        p = p.to(device)  

        logits = model(x)

        #compute weighted validation loss the same way
        per_ex_loss = criterion(logits, y)
        w = ply_weights(p).to(device)
        loss = (per_ex_loss * w).mean()

        total_loss += loss.item()
        total_acc += accuracy_from_logits(logits, y)
        n_batches += 1

    return total_loss / n_batches, total_acc / n_batches


def main():
    set_seed(SEED)

    os.makedirs(OUT_DIR, exist_ok=True) # create output folder

    # chooses between cpu and gpu
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # load dataset
    ds = ChessNPZDataset(DATA_NPZ)
    N = len(ds)
    print("Total examples:", N)

    # split into train and validation 95 to 5%
    n_val = int(VAL_FRAC * N)
    n_train = N - n_val

    # split is deterministic because generator with manual_seed
    train_ds, val_ds = random_split(
        ds,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )

    # dataloader builds batches and handles shuffling
    # shuffle=True only for training
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device == "cuda")
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,              # IMPORTANT: do not shuffle validation
        num_workers=NUM_WORKERS,
        pin_memory=(device == "cuda")
    )

    # build model and move to device
    model = ChessValueCNN(in_channels=18, hidden=64).to(device)

    # class weights, draws are more rare so weighing will improve model
    y_all = np.load(DATA_NPZ)["y"]
    counts = np.bincount(y_all, minlength=3).astype(np.float64)
    weights = counts.sum() / (3.0 * counts)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    # We need that to multiply by ply weights.
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="none")

    # AdamW updates weights using gradients
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_acc = -1.0

    # train for epochs
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_loss, va_acc = eval_one_epoch(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d} | "
            f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f}"
        )

        # Save best model
        if va_acc > best_val_acc:
            best_val_acc = va_acc

            # model.state_dict() is a Python dict of tensors: all learned weights.
            # torch.save writes it to disk.
            torch.save({"model_state": model.state_dict()}, BEST_PATH)

            print(f"  Saved new best checkpoint -> {BEST_PATH}")

    print("Done. Best val acc:", best_val_acc)


if __name__ == "__main__":
    main()
