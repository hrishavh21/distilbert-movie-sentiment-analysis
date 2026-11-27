import os
import sys
import argparse
import torch

sys.path.append(os.path.abspath('.'))

from Phase_1_Preprocessing.data_preprocessing import get_dataloaders, DEVICE
from Phase_2_Model_Training.model import load_model, checkpoint_path


def compute_metrics(model, loader):
    tp = tn = fp = fn = 0
    with torch.no_grad():
        for input_ids, attention_mask, labels in loader:
            preds = (torch.sigmoid(model(input_ids, attention_mask)) >= 0.5).float()
            tp += ((preds == 1) & (labels == 1)).sum().item()
            tn += ((preds == 0) & (labels == 0)).sum().item()
            fp += ((preds == 1) & (labels == 0)).sum().item()
            fn += ((preds == 0) & (labels == 1)).sum().item()
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    return dict(acc=(tp + tn) / total, precision=precision, recall=recall, f1=f1,
                tp=tp, tn=tn, fp=fp, fn=fn)


def show(name, m):
    print(f"\n--- {name} ---")
    print(f"Accuracy : {m['acc']*100:.2f}%")
    print(f"Precision: {m['precision']:.4f}")
    print(f"Recall   : {m['recall']:.4f}")
    print(f"F1 score : {m['f1']:.4f}")
    print("Confusion Matrix:")
    print("               Pred Neg   Pred Pos")
    print(f"Actual Neg     {m['tn']:8d}   {m['fp']:8d}")
    print(f"Actual Pos     {m['fn']:8d}   {m['tp']:8d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pooling", choices=["attention", "maxpool", "both"], default="both")
    args = parser.parse_args()
    poolings = ["attention", "maxpool"] if args.pooling == "both" else [args.pooling]

    _, _, imdb_loader, syn_loader, _ = get_dataloaders()

    summary = {}
    for pooling in poolings:
        path = checkpoint_path(pooling)
        if not os.path.exists(path):
            print(f"\n[{pooling}] checkpoint not found ({path}), skip.")
            continue
        model = load_model(path, DEVICE)
        print(f"\n================ {pooling.upper()} MODEL ================")
        imdb_m = compute_metrics(model, imdb_loader)
        syn_m = compute_metrics(model, syn_loader)
        show("IMDB test (25,000 long reviews)", imdb_m)
        show("Synthetic IMDB test (short edge-case reviews)", syn_m)
        summary[pooling] = (imdb_m["acc"], syn_m["acc"])

    if summary:
        print("\n================ COMPARISON ================")
        print(f"{'Model':<12}{'IMDB acc':>12}{'Synth acc':>12}")
        for pooling, (a, b) in summary.items():
            print(f"{pooling:<12}{a*100:>11.2f}%{b*100:>11.2f}%")
