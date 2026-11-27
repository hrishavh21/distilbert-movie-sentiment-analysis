import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.append(os.path.abspath('.'))

from Phase_1_Preprocessing.data_preprocessing import get_dataloaders, DEVICE, MODEL_NAME
from Phase_2_Model_Training.model import SentimentDistilBERT, checkpoint_path, CKPT_DIR


OUTPUT_DIM = 1
DROPOUT = 0.3
LEARNING_RATE = 2e-5
EPOCHS = 5
PATIENCE = 3
CLIP = 1.0


def accuracy_from_logits(logits, labels):
    return ((torch.sigmoid(logits) >= 0.5).float() == labels).float().mean().item()


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_acc = 0, 0
    for input_ids, attention_mask, labels in loader:
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
        total_loss += loss.item()
        total_acc += accuracy_from_logits(logits, labels)
    return total_loss / len(loader), total_acc / len(loader)


def evaluate_model(model, loader, criterion):
    model.eval()
    total_loss, total_acc = 0, 0
    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            logits = model(input_ids, attention_mask)
            total_loss += criterion(logits, labels).item()
            total_acc += accuracy_from_logits(logits, labels)
    return total_loss / len(loader), total_acc / len(loader)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooling", choices=["attention", "maxpool"], default="attention")
    args = parser.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = checkpoint_path(args.pooling)
    print(f"Using device: {DEVICE} | pooling: {args.pooling}")

    train_loader, val_loader, imdb_test_loader, syn_test_loader, _ = get_dataloaders()

    config = dict(
        model_name=MODEL_NAME,
        output_dim=OUTPUT_DIM,
        dropout=DROPOUT,
        pooling=args.pooling,
    )
    model = SentimentDistilBERT(**config).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()

    best_val_loss, bad_epochs = float('inf'), 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print("\nStarting Training...")
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        va_loss, va_acc = evaluate_model(model, val_loader, criterion)
        for k, v in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[k].append(v)

        print(f"\n--- Epoch {epoch}/{EPOCHS} ---")
        print(f"Train Loss: {tr_loss:.3f} | Train Acc: {tr_acc*100:.2f}%")
        print(f"Valid Loss: {va_loss:.3f} | Valid Acc: {va_acc*100:.2f}%")

        if va_loss < best_val_loss:
            best_val_loss, bad_epochs = va_loss, 0
            torch.save({"model_state_dict": model.state_dict(), "config": config}, ckpt_path)
            print(">> Best model saved")
        else:
            bad_epochs += 1
            print(f"No improvement ({bad_epochs}/{PATIENCE})")
            if bad_epochs >= PATIENCE:
                print("Early stopping!")
                break

    best = SentimentDistilBERT(**config).to(DEVICE)
    best.load_state_dict(torch.load(ckpt_path, map_location=DEVICE)["model_state_dict"])
    imdb_loss, imdb_acc = evaluate_model(best, imdb_test_loader, criterion)
    syn_loss, syn_acc = evaluate_model(best, syn_test_loader, criterion)
    print(f"\n===== FINAL TEST RESULTS ({args.pooling}) =====")
    print(f"IMDB           (long reviews)  : Loss {imdb_loss:.3f} | Acc {imdb_acc*100:.2f}%")
    print(f"Synthetic IMDB (short reviews) : Loss {syn_loss:.3f} | Acc {syn_acc*100:.2f}%")

    try:
        import matplotlib.pyplot as plt
        os.makedirs("plots", exist_ok=True)
        for name, a, b in (("loss", "train_loss", "val_loss"), ("accuracy", "train_acc", "val_acc")):
            plt.figure(figsize=(8, 5))
            plt.plot(history[a], label="Train")
            plt.plot(history[b], label="Validation")
            plt.xlabel("Epoch"); plt.ylabel(name.capitalize()); plt.legend()
            plt.title(f"{args.pooling}: Train vs Validation {name.capitalize()}")
            plt.savefig(f"plots/{args.pooling}_{name}_graph.png")
            plt.close()
        print("Plots saved in plots/ folder")
    except ImportError:
        print("matplotlib not installed, plots skip (pip install matplotlib)")

    print("\nPhase 2 Model Training is Complete!")
