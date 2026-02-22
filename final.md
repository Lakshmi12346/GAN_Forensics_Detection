Write-Host "`n=== RUNNING MINIMAL PIPELINE ===" -ForegroundColor Cyan

$minimalPipeline = @'
import sys
import os
sys.path.insert(0, '.')

import torch
import numpy as np
from pathlib import Path
import yaml

print("Running minimal pipeline...")

# Load config
with open("config.yaml", 'r') as f:
    config = yaml.safe_load(f)

# Update results directory in config
config['paths']['results_dir'] = "./results"

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Extract features
from src.feature_extractor import FeatureExtractor
print("Extracting features...")
feature_extractor = FeatureExtractor(config['features'])
all_features, all_labels = feature_extractor.extract_features()

print(f"Extracted {len(all_features)} samples with {all_features.shape[1]} features")

# Update model config with actual feature dimension
actual_dim = all_features.shape[1]
config['model']['input_dim'] = actual_dim
print(f"Model input dimension: {actual_dim}")

# Split data
n_samples = len(all_labels)
n_train = int(0.7 * n_samples)
n_val = int(0.15 * n_samples)

indices = np.random.permutation(n_samples)
train_idx = indices[:n_train]
val_idx = indices[n_train:n_train+n_val]
test_idx = indices[n_train+n_val:]

train_features = all_features[train_idx]
train_labels = all_labels[train_idx]
val_features = all_features[val_idx]
val_labels = all_labels[val_idx]
test_features = all_features[test_idx]
test_labels = all_labels[test_idx]

print(f"Split: Train={len(train_labels)}, Val={len(val_labels)}, Test={len(test_labels)}")

# Create datasets
train_dataset = torch.utils.data.TensorDataset(
    torch.tensor(train_features, dtype=torch.float32),
    torch.tensor(train_labels, dtype=torch.long)
)
val_dataset = torch.utils.data.TensorDataset(
    torch.tensor(val_features, dtype=torch.float32),
    torch.tensor(val_labels, dtype=torch.long)
)
test_dataset = torch.utils.data.TensorDataset(
    torch.tensor(test_features, dtype=torch.float32),
    torch.tensor(test_labels, dtype=torch.long)
)

# Create data loaders
batch_size = config['training'].get('batch_size', 16)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Create model
from src.models.gan_forensics_model import GANForensicsModel
model = GANForensicsModel(**config['model'])
model = model.to(device)
print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")

# Train for just 3 epochs to test
print("\nTraining for 3 epochs...")
from src.train import Trainer
trainer = Trainer(model, train_loader, val_loader, device, config)

# Modify trainer to only run 3 epochs
trainer.epochs = 3
trainer.train()

# Save minimal results
print("\nSaving minimal results...")
results_dir = Path(config['paths']['results_dir'])
results_dir.mkdir(exist_ok=True)

# Save training history
import pandas as pd
if hasattr(trainer, 'history') and trainer.history:
    df = pd.DataFrame(trainer.history)
    df.to_csv(results_dir / "training_history.csv", index=False)
    print(f"Saved training history: {len(df)} epochs")

# Quick evaluation
print("\nQuick evaluation...")
model.eval()
test_correct = 0
test_total = 0

with torch.no_grad():
    for features, labels in test_loader:
        features = features.to(device)
        labels = labels.to(device)
        outputs = model(features)
        _, predicted = torch.max(outputs, 1)
        test_total += labels.size(0)
        test_correct += (predicted == labels).sum().item()

test_accuracy = 100 * test_correct / test_total if test_total > 0 else 0
print(f"Test accuracy: {test_accuracy:.2f}%")

# Save evaluation metrics
eval_metrics = {"accuracy": test_accuracy / 100}
pd.DataFrame([eval_metrics]).to_csv(results_dir / "evaluation_metrics.csv", index=False)
print(f"Saved evaluation metrics")

# Save model
model_dir = Path(config['paths']['model_save_dir'])
model_dir.mkdir(exist_ok=True)
torch.save(model.state_dict(), model_dir / "best_model.pth")
print(f"Saved model to {model_dir / 'best_model.pth'}")

print("\n✓ Minimal pipeline completed!")
'@

$minimalPipeline | Set-Content "minimal_pipeline.py" -Encoding UTF8
python minimal_pipeline.py

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n✓ Minimal pipeline completed successfully!" -ForegroundColor Green
    
    # Check what was created
    Write-Host "`nFiles created:" -ForegroundColor Cyan
    if (Test-Path "results") {
        Get-ChildItem "results" -File | Format-Table Name, Length, LastWriteTime
    }
    if (Test-Path "models\saved_models\best_model.pth") {
        $modelFile = Get-Item "models\saved_models\best_model.pth"
        Write-Host "Model saved: $($modelFile.Name) ($("{0:N0}" -f $modelFile.Length) bytes)" -ForegroundColor Green
    }
} else {
    Write-Host "`n✗ Minimal pipeline failed!" -ForegroundColor Red
}

Remove-Item "minimal_pipeline.py" -Force -ErrorAction SilentlyContinue