import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from models.hybrid_model import HybridCNNTransformer
from utils.dataset_loader import MultiDomainForgeryDataset, CLASS_NAMES, DOMAIN_NAMES
from utils.preprocessing import get_transforms
from evaluation.metrics import compute_classification_metrics
from evaluation.plots import plot_confusion_matrix, plot_roc_curves


def parse_args():
    parser = argparse.ArgumentParser(description="Train hybrid CNN+Transformer on 6-class task")
    parser.add_argument("--data_root", type=str, required=True, help="Path to dataset root (dataset/)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out_dir", type=str, default="results_single")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_tf, val_tf = get_transforms(224)

    # For a simple single split we can treat everything as training data
    # and sample a small validation set; for proper evaluation use kfold_train.py
    from utils.dataset_loader import _build_image_list

    paths, y_class, y_domain = _build_image_list(args.data_root)
    n_total = len(paths)
    n_val = int(0.2 * n_total)

    train_paths = paths[n_val:]
    val_paths = paths[:n_val]
    train_y_class = y_class[n_val:]
    val_y_class = y_class[:n_val]
    train_y_domain = y_domain[n_val:]
    val_y_domain = y_domain[:n_val]

    train_ds = MultiDomainForgeryDataset(train_paths, train_y_class, train_y_domain, transform=train_tf)
    val_ds = MultiDomainForgeryDataset(val_paths, val_y_class, val_y_domain, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = HybridCNNTransformer().to(device)

    criterion_main = nn.CrossEntropyLoss()
    criterion_domain = nn.CrossEntropyLoss()

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_f1 = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for imgs, y_cls, y_dom, _ in train_loader:
            imgs = imgs.to(device)
            y_cls = y_cls.to(device)
            y_dom = y_dom.to(device)

            optimizer.zero_grad()
            logits_main, logits_domain = model(imgs)
            loss_main = criterion_main(logits_main, y_cls)
            loss_dom = criterion_domain(logits_domain, y_dom)
            loss = loss_main + 0.3 * loss_dom
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)

        avg_train_loss = total_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        all_true = []
        all_pred = []
        all_prob = []
        with torch.no_grad():
            for imgs, y_cls, y_dom, _ in val_loader:
                imgs = imgs.to(device)
                y_cls = y_cls.to(device)
                logits_main, _ = model(imgs)
                probs = torch.softmax(logits_main, dim=-1)
                preds = probs.argmax(dim=-1)

                all_true.extend(y_cls.cpu().tolist())
                all_pred.extend(preds.cpu().tolist())
                all_prob.extend(probs.cpu().tolist())

        metrics = compute_classification_metrics(all_true, all_pred, all_prob)
        f1 = metrics["f1_weighted"]
        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_f1={f1:.4f}, acc={metrics['accuracy']:.4f}")

        scheduler.step()

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), out_dir / "best_model.pth")
            print("Saved new best model.")

    # Final metrics & plots
    cm = metrics["confusion_matrix"]
    plot_confusion_matrix(cm, CLASS_NAMES, str(out_dir / "confusion_matrix.png"))
    plot_roc_curves(all_true, all_prob, CLASS_NAMES, str(out_dir / "roc_curves.png"))


if __name__ == "__main__":
    main()
