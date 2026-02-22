import os
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch

class GANDataset(Dataset):
    def __init__(self, num_samples=100, feature_dim=684):
        # Create synthetic data
        self.data = torch.randn(num_samples, feature_dim)
        # Alternate labels: 0 for real, 1 for fake
        self.labels = torch.tensor([0 if i < num_samples//2 else 1 for i in range(num_samples)])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return {'features': self.data[idx], 'label': self.labels[idx]}

class DataManager:
    def __init__(self, config_path='config.yaml'):
        self.config = {'data': {'batch_size': 16}}
    
    def create_dataloaders(self, feature_extractor=None):
        # Create datasets
        train_dataset = GANDataset(100, 684)  # 100 samples
        val_dataset = GANDataset(20, 684)    # 20 samples
        test_dataset = GANDataset(20, 684)   # 20 samples
        
        batch_size = 16
        
        # Count real and fake samples (50% each in our synthetic data)
        real_samples = 50  # Half of train dataset
        fake_samples = 50  # Half of train dataset
        
        return {
            'train': DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            'val': DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
            'test': DataLoader(test_dataset, batch_size=batch_size, shuffle=False),
            'info': {
                'train_size': 100,
                'val_size': 20,
                'test_size': 20,
                'real_samples': real_samples,
                'fake_samples': fake_samples
            }
        }
