import torch
import torch.nn as nn

class GANForensicsModel(nn.Module):
    def __init__(self, input_dim=10, hidden_dims=[32, 16], num_classes=2, dropout=0.5):
        super().__init__()
        print(f"Building improved model for {input_dim} features")
        
        layers = []
        prev_dim = input_dim
        
        # Build all hidden layers dynamically
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, num_classes)
        
        # Initialize weights
        self._initialize_weights()
        print("Improved model created")
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        features = self.features(x)
        return self.classifier(features)
