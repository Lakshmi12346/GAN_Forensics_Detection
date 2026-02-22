import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import pandas as pd
from pathlib import Path

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        
    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.early_stop

class Trainer:
    def __init__(self, model, train_loader, val_loader, device, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config['training'].get('learning_rate', 0.001),
            weight_decay=config['training'].get('weight_decay', 0.0)
        )
        
        self.epochs = config['training'].get('epochs', 30)
        self.early_stopping_patience = config['training'].get('early_stopping_patience', 10)
        
        self.early_stopping = EarlyStopping(patience=self.early_stopping_patience)
        self.best_val_acc = 0
        self.history = []
        
    def train(self):
        for epoch in range(self.epochs):
            # Training
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.epochs}')
            for batch_idx, (features, labels) in enumerate(pbar):
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
                
                pbar.set_postfix({'loss': loss.item()})
            
            train_acc = 100 * train_correct / train_total if train_total > 0 else 0
            avg_train_loss = train_loss / len(self.train_loader) if len(self.train_loader) > 0 else 0
            
            # Validation
            val_loss, val_acc = self.validate()
            
            print(f'Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            
            # Save history
            self.history.append({
                'epoch': epoch + 1,
                'train_loss': avg_train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc
            })
            
            # Check early stopping
            if self.early_stopping(val_loss):
                print('Early stopping triggered')
                break
            
            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_model()
                print(f'Saved best model with validation accuracy: {val_acc:.2f}%')
        
        # Save training history
        self.save_history()
    
    def validate(self):
        self.model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for features, labels in self.val_loader:
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        avg_val_loss = val_loss / len(self.val_loader) if len(self.val_loader) > 0 else 0
        val_acc = 100 * val_correct / val_total if val_total > 0 else 0
        
        return avg_val_loss, val_acc
    
    def save_model(self):
        save_dir = Path(self.config['paths']['model_save_dir'])
        save_dir.mkdir(parents=True, exist_ok=True)
        model_path = save_dir / 'best_model.pth'
        torch.save(self.model.state_dict(), model_path)
        print(f'Model saved to {model_path}')
    
    def save_history(self):
        save_dir = Path(self.config['paths']['results_dir'])
        save_dir.mkdir(parents=True, exist_ok=True)
        history_path = save_dir / 'training_history.csv'
        df = pd.DataFrame(self.history)
        df.to_csv(history_path, index=False)
        print(f'Training history saved to {history_path}')
