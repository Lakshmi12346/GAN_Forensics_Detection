import sys
import os

# Add the fix directly to the evaluate.py file
evaluate_file = "src/evaluate.py"

if os.path.exists(evaluate_file):
    with open(evaluate_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find and replace the problematic line
    old_line = "    correct_mask = (all_predictions == all_labels)"
    new_line = '''    # First, compute predictions
    import torch
    import numpy as np
    with torch.no_grad():
        device = next(self.model.parameters()).device
        features_tensor = torch.tensor(np.array(all_features), dtype=torch.float32).to(device)
        outputs = self.model(features_tensor)
        all_predictions = torch.argmax(outputs, dim=1).cpu().numpy()
    
    correct_mask = (all_predictions == all_labels)'''
    
    if old_line in content:
        content = content.replace(old_line, new_line)
        with open(evaluate_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print("Fixed evaluate.py successfully!")
    else:
        print("Could not find the problematic line. Here's the file content:")
        print(content[content.find("def _analyze_attention"):content.find("def _analyze_attention")+500])
else:
    print(f"File {evaluate_file} not found!")
