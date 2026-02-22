import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from models.hybrid_model import HybridCNNTransformer
from utils.preprocessing import get_transforms
from utils.dataset_loader import create_stratified_kfold_loaders, CLASS_NAMES
from evaluation.metrics import compute_classification_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="3-fold stratified training for hybrid model")
    parser.add_argument("--data_root", type=str, required=True, help="Path to dataset root (dataset/)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out_dir", type=str, default="results_kfold")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_tf, val_tf = get_transforms(224)

    folds = create_stratified_kfold_loaders(
        root=args.data_root,
        transform_train=train_tf,
        transform_val=val_tf,
        batch_size=args.batch_size,
        n_splits=3,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_results = []

    for fold_idx, (train_loader, val_loader) in enumerate(folds, start=1):
        print(f"=== Fold {fold_idx} / {len(folds)} ===")
        model = HybridCNNTransformer().to(device)
        criterion_main = nn.CrossEntropyLoss()
        criterion_domain = nn.CrossEntropyLoss()
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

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
            print(f"Fold {fold_idx} Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_f1={f1:.4f}")
            scheduler.step()

            if f1 > best_f1:
                best_f1 = f1
                torch.save(model.state_dict(), out_dir / f"best_model_fold{fold_idx}.pth")

        fold_results.append({"fold": fold_idx, "best_f1": best_f1})

    print("=== K-Fold Summary ===")
    for res in fold_results:
        print(f"Fold {res['fold']}: best F1 (weighted) = {res['best_f1']:.4f}")


if __name__ == "__main__":
    main()
