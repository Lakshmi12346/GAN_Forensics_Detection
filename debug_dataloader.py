import sys
import os
sys.path.insert(0, '.')

# Mock the necessary components to test
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# Create a simple test dataset
test_features = np.random.randn(20, 684)  # 20 samples, 684 features
test_labels = np.random.randint(0, 2, 20)  # Binary labels

# Create TensorDataset
test_dataset = TensorDataset(
    torch.tensor(test_features, dtype=torch.float32),
    torch.tensor(test_labels, dtype=torch.long)
)

# Create DataLoader
test_loader = DataLoader(test_dataset, batch_size=10, shuffle=False)

# Check what the data loader returns
print("Testing DataLoader output:")
for batch_idx, batch in enumerate(test_loader):
    print(f"\nBatch {batch_idx}:")
    print(f"  Type: {type(batch)}")
    print(f"  Length: {len(batch)}")
    
    if isinstance(batch, (list, tuple)):
        for i, item in enumerate(batch):
            print(f"  Item {i}: Type={type(item)}, Shape={item.shape if hasattr(item, 'shape') else 'N/A'}")
    else:
        print(f"  Batch is not list/tuple: {batch}")
    
    if batch_idx >= 1:  # Just check first 2 batches
        break

print("\nDataLoader test completed.")
