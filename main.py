import argparse
import os
import logging
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import TensorDataset, DataLoader

from src.feature_extractor import FeatureExtractor
from src.models.gan_forensics_model import GANForensicsModel
from src.models.cnn_transformer_model import CNNTransformerModel
from src.train import Trainer
from src.evaluate import Evaluator


def set_seed(seed: int) -> None:
	"""Set random seeds for reproducibility."""
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def setup_logging(config: dict = None) -> logging.Logger:
	"""Basic logger setup for this main script."""
	logger = logging.getLogger("GAN_Forensics_Main")
	if logger.handlers:
		return logger

	logger.setLevel(logging.INFO)
	handler = logging.StreamHandler()
	formatter = logging.Formatter(
		"%(asctime)s - %(name)s - %(levelname)s - %(message)s",
		datefmt="%Y-%m-%d %H:%M:%S",
	)
	handler.setFormatter(formatter)
	logger.addHandler(handler)
	return logger


def parse_args():
	parser = argparse.ArgumentParser(description="GAN Forensics Detection - Simple Pipeline")
	parser.add_argument("--mode", type=str, default="full_pipeline",
						choices=["train", "evaluate", "full_pipeline"],
						help="Operation mode")
	parser.add_argument("--config", type=str, default="config.yaml",
						help="Path to configuration file")
	parser.add_argument("--data_dir", type=str, default=None,
						help="Root directory of the (cleaned) dataset containing real/ and fake/ subfolders")
	parser.add_argument("--real_dir", type=str, default=None,
						help="Subdirectory name for real images relative to data_dir")
	parser.add_argument("--fake_dir", type=str, default=None,
						help="Subdirectory name for fake images relative to data_dir")
	parser.add_argument("--seed", type=int, default=42,
						help="Random seed")
	return parser.parse_args()


def load_config(config_path: str) -> dict:
	with open(config_path, "r") as f:
		return yaml.safe_load(f)


def clear_results(config: dict) -> None:
	"""Remove previous results files to start from a clean state."""
	results_dir = Path(config.get("paths", {}).get("results_dir", "./results"))
	if not results_dir.exists():
		return

	for path in results_dir.rglob("*"):
		try:
			if path.is_file():
				path.unlink()
		except Exception as e:
			print(f"Warning: Could not remove {path}: {e}")


def build_dataloaders(config: dict):
	"""Extract denoised features and build train/val/test dataloaders."""
	extractor = FeatureExtractor(config)
	(train_features,
	 train_labels,
	 val_features,
	 val_labels,
	 test_features,
	 test_labels) = extractor.extract_all_features()

	input_dim = train_features.shape[1]

	# Convert to tensors
	train_dataset = TensorDataset(
		torch.from_numpy(train_features).float(),
		torch.from_numpy(train_labels).long(),
	)
	val_dataset = TensorDataset(
		torch.from_numpy(val_features).float(),
		torch.from_numpy(val_labels).long(),
	)
	test_dataset = TensorDataset(
		torch.from_numpy(test_features).float(),
		torch.from_numpy(test_labels).long(),
	)

	batch_size = config.get("training", {}).get("batch_size", 16)

	train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
	val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
	test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

	return train_loader, val_loader, test_loader, input_dim


def build_model(config: dict, input_dim: int) -> GANForensicsModel:
	model_cfg = config.get("model", {})
	model_type = model_cfg.get("type", "mlp").lower()
	hidden_dims = model_cfg.get("hidden_dims", [32, 16])
	num_classes = model_cfg.get("num_classes", 2)
	dropout = model_cfg.get("dropout", 0.5)

	if model_type == "cnn_transformer":
		model = CNNTransformerModel(
			input_dim=input_dim,
			num_classes=num_classes,
			conv_channels=hidden_dims[0] if hidden_dims else 32,
			dropout=dropout,
		)
	else:
		model = GANForensicsModel(
			input_dim=input_dim,
			hidden_dims=hidden_dims,
			num_classes=num_classes,
			dropout=dropout,
		)
	return model


def load_trained_model(model: GANForensicsModel, config: dict, device: torch.device) -> bool:
	"""Load best_model.pth if available. Returns True if loaded."""
	save_dir = Path(config.get("paths", {}).get("model_save_dir", "./models/saved_models"))
	model_path = save_dir / "best_model.pth"
	if not model_path.exists():
		print(f"Warning: Trained model not found at {model_path}")
		return False

	state_dict = torch.load(model_path, map_location=device)
	model.load_state_dict(state_dict)
	model.to(device)
	print(f"Loaded trained model from {model_path}")
	return True


def main():
	args = parse_args()

	# Load config and set up basics
	config = load_config(args.config)

	# Override data paths if provided, to point to a cleaned dataset
	data_cfg = config.setdefault("data", {})
	if args.data_dir is not None:
		data_cfg["data_dir"] = args.data_dir
	if args.real_dir is not None:
		data_cfg["real_dir"] = args.real_dir
	if args.fake_dir is not None:
		data_cfg["fake_dir"] = args.fake_dir

	set_seed(args.seed)
	logger = setup_logging(config)
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	logger.info(f"Running mode: {args.mode}")

	# Always start from a clean results directory as requested
	clear_results(config)

	# Build data loaders from denoised features
	train_loader, val_loader, test_loader, input_dim = build_dataloaders(config)

	# Build model
	model = build_model(config, input_dim).to(device)

	if args.mode in ("train", "full_pipeline"):
		logger.info("Starting training on denoised data...")
		trainer = Trainer(model, train_loader, val_loader, device, config)
		trainer.train()

	if args.mode in ("evaluate", "full_pipeline"):
		# If we just trained, model is already up to date; otherwise try to load
		if args.mode == "evaluate":
			loaded = load_trained_model(model, config, device)
			if not loaded:
				return

		logger.info("Evaluating model on denoised test data...")
		evaluator = Evaluator(model, device, config)
		evaluator.evaluate(test_loader)


if __name__ == "__main__":
	main()

