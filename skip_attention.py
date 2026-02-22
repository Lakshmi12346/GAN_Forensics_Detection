import sys
import os

evaluate_file = "src/evaluate.py"

if os.path.exists(evaluate_file):
    with open(evaluate_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # Comment out the problematic line
    with open(evaluate_file, 'w', encoding='utf-8') as f:
        for line in lines:
            if "self.results['attention_analysis'] = self._analyze_attention" in line:
                f.write(f"        # {line.strip()}  # Temporarily disabled\n")
            else:
                f.write(line)
    
    print("Disabled attention analysis. Pipeline should run now.")
