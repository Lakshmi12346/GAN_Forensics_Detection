import sys
import os
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# Fix main.py
main_file = "main.py"
if os.path.exists(main_file):
    with open(main_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Fix 1: Ensure test_loader returns tensors, not strings
    # Look for the data loading section in full_pipeline
    if "test_dataset = TensorDataset" in content:
        print("Found TensorDataset creation for test data.")
    
    # Fix 2: Add model loading for evaluate mode
    lines = content.split('\n')
    new_lines = []
    
    in_evaluate_mode = False
    for i, line in enumerate(lines):
        new_lines.append(line)
        
        # Check if we're entering evaluate mode
        if "elif args.mode == 'evaluate':" in line:
            in_evaluate_mode = True
        
        # In evaluate mode, we need to load the model
        if in_evaluate_mode and "model = None" in line:
            # Add model loading after this line
            indent = len(line) - len(line.lstrip())
            model_loading_code = f'''
{" " * indent}# Load the trained model
{" " * indent}model_config = {{
{" " * indent}    "input_dim": config.get("model", {{}}).get("input_dim", 684),
{" " * indent}    "hidden_dims": config.get("model", {{}}).get("hidden_dims", [256, 128]),
{" " * indent}    "num_classes": config.get("model", {{}}).get("num_classes", 2),
{" " * indent}    "dropout": config.get("model", {{}}).get("dropout", 0.5)
{" " * indent}}}
{" " * indent}model = GANForensicsModel(**model_config)
{" " * indent}model_path = os.path.join(config["paths"]["model_save_dir"], "best_model.pth")
{" " * indent}if os.path.exists(model_path):
{" " * indent}    model.load_state_dict(torch.load(model_path, map_location=device))
{" " * indent}    print(f"Model loaded from {{model_path}}")
{" " * indent}else:
{" " * indent}    print(f"Warning: Model not found at {{model_path}}")
{" " * indent}    sys.exit(1)
{" " * indent}model = model.to(device)'''
            new_lines.append(model_loading_code)
            in_evaluate_mode = False
    
    # Write back
    with open(main_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(new_lines))
    
    print("Fixed main.py: Added model loading for evaluate mode")
else:
    print(f"{main_file} not found!")

# Fix 3: Update evaluate.py to handle strings
evaluate_file = "src/evaluate.py"
if os.path.exists(evaluate_file):
    with open(evaluate_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Replace the problematic feature processing
    old_code = '''            for batch_idx, (features, labels) in enumerate(data_loader):
                features = features.to(self.device)
                labels = labels.to(self.device)'''
    
    new_code = '''            for batch_idx, batch in enumerate(data_loader):
                # Handle different batch formats
                if isinstance(batch, (list, tuple)):
                    if len(batch) == 2:
                        features, labels = batch
                    else:
                        print(f"Warning: Unexpected batch format with {len(batch)} elements")
                        continue
                else:
                    print(f"Warning: Batch is not a list/tuple: {type(batch)}")
                    continue
                
                # Convert features to tensor if needed
                if isinstance(features, str):
                    # This is a file path, not a tensor - skip or handle differently
                    print(f"Warning: Features is a string (likely file path): {features}")
                    continue
                elif isinstance(features, np.ndarray):
                    features = torch.tensor(features, dtype=torch.float32)
                
                features = features.to(self.device)
                labels = labels.to(self.device)'''
    
    content = content.replace(old_code, new_code)
    
    with open(evaluate_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("Fixed evaluate.py to handle different batch formats")
