import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
import json
import warnings

class Evaluator:
    def __init__(self, model, device, config=None):
        self.model = model
        self.device = device
        self.config = config or {
            'paths': {
                'results_dir': './results'
            }
        }
        self.results = {}
        
    def evaluate(self, data_loader):
        """Evaluate model on test data."""
        self.model.eval()
        
        # Collect all outputs
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(data_loader):
                # Handle batch - ensure it's a tuple of (features, labels)
                if isinstance(batch, (list, tuple)) and len(batch) == 2:
                    features, labels = batch
                    
                    # Convert to tensors if needed
                    if not isinstance(features, torch.Tensor):
                        try:
                            features = torch.tensor(features, dtype=torch.float32)
                        except:
                            print(f"Warning: Could not convert features to tensor in batch {batch_idx}")
                            continue
                    
                    if not isinstance(labels, torch.Tensor):
                        try:
                            labels = torch.tensor(labels, dtype=torch.long)
                        except:
                            print(f"Warning: Could not convert labels to tensor in batch {batch_idx}")
                            continue
                    
                    # Move to device
                    features = features.to(self.device)
                    labels = labels.to(self.device)
                    
                    # Forward pass
                    outputs = self.model(features)
                    
                    # Get predictions
                    if outputs.dim() == 1:
                        # Binary classification with single output
                        probabilities = torch.sigmoid(outputs)
                        predictions = (probabilities > 0.5).long()
                        all_probabilities.extend(probabilities.cpu().numpy())
                    else:
                        # Multi-class classification
                        probabilities = torch.softmax(outputs, dim=1)
                        _, predictions = torch.max(outputs, 1)
                        all_probabilities.extend(probabilities.cpu().numpy())
                    
                    all_predictions.extend(predictions.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                else:
                    print(f"Warning: Unexpected batch format in batch {batch_idx}: {type(batch)}")
                    continue
        
        if len(all_predictions) == 0:
            print("Error: No predictions made. Check data loader.")
            self.results['accuracy'] = 0
            return self.results
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        try:
            self.results['accuracy'] = float(accuracy_score(all_labels, all_predictions))
            self.results['classification_report'] = classification_report(all_labels, all_predictions, output_dict=True)
            self.results['confusion_matrix'] = confusion_matrix(all_labels, all_predictions).tolist()
            
            # Try to calculate ROC AUC
            if len(np.unique(all_labels)) == 2:
                if all_probabilities.ndim == 2 and all_probabilities.shape[1] == 2:
                    # Binary with 2D probabilities
                    self.results['roc_auc'] = float(roc_auc_score(all_labels, all_probabilities[:, 1]))
                elif all_probabilities.ndim == 1:
                    # Binary with 1D probabilities
                    self.results['roc_auc'] = float(roc_auc_score(all_labels, all_probabilities))
                else:
                    self.results['roc_auc'] = None
            else:
                self.results['roc_auc'] = None
        except Exception as e:
            print(f"Warning: Error calculating metrics: {e}")
            self.results['accuracy'] = 0
        
        # Skip attention analysis for now
        self.results['attention_analysis'] = {}
        
        # Generate visualizations if we have results
        try:
            self._generate_visualizations(all_predictions, all_labels, all_probabilities)
            self._save_results(all_predictions, all_labels, all_probabilities)
        except Exception as e:
            print(f"Warning: Could not generate visualizations: {e}")
        
        return self.results
    
    def _generate_visualizations(self, predictions, labels, probabilities):
        """Generate evaluation visualizations."""
        output_dir = Path(self.config['paths']['results_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(labels, predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(output_dir / 'confusion_matrix.png')
        plt.close()
        
        # 2. ROC Curve (for binary classification)
        if len(np.unique(labels)) == 2 and self.results.get('roc_auc') is not None:
            from sklearn.metrics import roc_curve
            
            if probabilities.ndim == 2 and probabilities.shape[1] == 2:
                probs_for_roc = probabilities[:, 1]
            elif probabilities.ndim == 1:
                probs_for_roc = probabilities
            else:
                return
            
            fpr, tpr, _ = roc_curve(labels, probs_for_roc)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {self.results.get("roc_auc", "N/A"):.2f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('ROC Curve')
            plt.legend()
            plt.grid(True)
            plt.savefig(output_dir / 'roc_curve.png')
            plt.close()
        
        # 3. Class Distribution
        plt.figure(figsize=(8, 6))
        unique, counts = np.unique(predictions, return_counts=True)
        if len(unique) == 2:
            plt.bar(['Real', 'Fake'], counts)
        else:
            plt.bar([str(u) for u in unique], counts)
        plt.title('Predicted Class Distribution')
        plt.ylabel('Count')
        plt.savefig(output_dir / 'class_distribution.png')
        plt.close()
    
    def _save_results(self, predictions, labels, probabilities):
        """Save evaluation results and per-sample predictions to disk."""
        output_dir = Path(self.config['paths']['results_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert numpy types to Python native types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            else:
                return obj
        
        results_dict = convert_numpy_types(self.results)
        
        # Save aggregate results as JSON
        with open(output_dir / 'evaluation_results.json', 'w') as f:
            json.dump(results_dict, f, indent=4)
        
        # Save as CSV (flattened)
        flat_results = {
            'accuracy': results_dict['accuracy'],
            'roc_auc': results_dict.get('roc_auc', None),
        }
        
        # Add per-class metrics
        if 'classification_report' in results_dict:
            for class_name, metrics in results_dict['classification_report'].items():
                if class_name.isdigit():
                    for metric_name, value in metrics.items():
                        flat_results[f'class_{class_name}_{metric_name}'] = value
        
        pd.DataFrame([flat_results]).to_csv(output_dir / 'evaluation_metrics.csv', index=False)

        # Save per-sample predictions with confidence scores
        preds = np.asarray(predictions)
        trues = np.asarray(labels)
        probs = np.asarray(probabilities)

        if probs.ndim == 1:
            # Binary: probability of class 1; confidence is max(p, 1-p)
            prob_class1 = probs
            prob_class0 = 1.0 - prob_class1
            conf = np.maximum(prob_class0, prob_class1)
        elif probs.ndim == 2:
            # Multi-class: confidence is max over classes
            conf = probs.max(axis=1)
        else:
            conf = np.ones_like(preds, dtype=float)

        df_preds = pd.DataFrame({
            'sample_index': np.arange(len(preds)),
            'true_label': trues,
            'predicted_label': preds,
            'confidence_score': conf,
        })
        df_preds.to_csv(output_dir / 'predictions_with_confidence.csv', index=False)

        print(f"Results saved to {output_dir}")
