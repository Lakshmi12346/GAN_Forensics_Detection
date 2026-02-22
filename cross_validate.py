import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import TensorDataset, DataLoader

from src.feature_extractor import FeatureExtractor
from src.models.gan_forensics_model import GANForensicsModel
from src.models.cnn_transformer_model import CNNTransformerModel
from src.train import Trainer
from src.evaluate import Evaluator
from main import set_seed
import yaml
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="5-fold stratified cross-validation")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to configuration file")
    parser.add_argument("--n_splits", type=int, default=5,
                        help="Number of CV folds")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for shuffling")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def build_model(config: dict, input_dim: int):
    model_cfg = config.get("model", {})
    model_type = model_cfg.get("type", "mlp").lower()
    hidden_dims = model_cfg.get("hidden_dims", [32, 16])
    num_classes = model_cfg.get("num_classes", 2)
    dropout = model_cfg.get("dropout", 0.5)

    if model_type == "cnn_transformer":
        return CNNTransformerModel(
            input_dim=input_dim,
            num_classes=num_classes,
            conv_channels=hidden_dims[0] if hidden_dims else 32,
            dropout=dropout,
        )
    else:
        return GANForensicsModel(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            num_classes=num_classes,
            dropout=dropout,
        )


def main():
    args = parse_args()
    config = load_config(args.config)
    set_seed(args.seed)

    # Extract full feature set (no internal train/val/test split)
    extractor = FeatureExtractor(config)
    features, labels = extractor.extract_features()
    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)

    input_dim = features.shape[1]
    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cv_metrics = []

    base_results_dir = Path(config.get("paths", {}).get("results_dir", "./results")) / "cv"

    fold_idx = 0
    for train_idx, val_idx in skf.split(features, labels):
        fold_idx += 1
        fold_name = f"fold_{fold_idx}"
        fold_config = deepcopy(config)

        # Direct fold outputs to a separate subdirectory
        paths = fold_config.setdefault("paths", {})
        paths["results_dir"] = str(base_results_dir / fold_name)
        paths["model_save_dir"] = str(base_results_dir / fold_name / "models")

        X_train, y_train = features[train_idx], labels[train_idx]
        X_val, y_val = features[val_idx], labels[val_idx]

        train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))

        batch_size = fold_config.get("training", {}).get("batch_size", 16)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        model = build_model(fold_config, input_dim).to(device)
        trainer = Trainer(model, train_loader, val_loader, device, fold_config)
        trainer.train()

        evaluator = Evaluator(model, device, fold_config)
        results = evaluator.evaluate(val_loader)

        cv_metrics.append({
            "fold": fold_idx,
            "accuracy": results.get("accuracy", 0.0),
            "roc_auc": results.get("roc_auc", None),
        })

    # Save CV summary
    base_results_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(cv_metrics)
    df.to_csv(base_results_dir / "cv_results.csv", index=False)

    # Also print mean accuracy
    print("\nCross-validation results (accuracy):")
    print(df)
    print(f"Mean accuracy: {df['accuracy'].mean():.4f} +/- {df['accuracy'].std():.4f}")


if __name__ == "__main__":
    main()
