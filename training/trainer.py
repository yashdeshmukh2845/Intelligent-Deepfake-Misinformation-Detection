import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import logging
from tqdm import tqdm
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DeepfakeTrainer:
    def __init__(self, model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, device: str = 'cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.criterion = nn.BCELoss()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=1e-4)
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=3, verbose=True
        )
        
        # Mixed Precision
        self.scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))
        
    def train_epoch(self) -> float:
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for frames, rppg_sigs, audio_feats, labels in pbar:
            frames = frames.to(self.device)
            rppg_sigs = rppg_sigs.to(self.device)
            audio_feats = audio_feats.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Autocast for mixed precision
            with torch.cuda.amp.autocast(enabled=(self.device == 'cuda')):
                outputs = self.model(frames, rppg_sigs, audio_feats)
                loss = self.criterion(outputs, labels)
                
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        return total_loss / len(self.train_loader)
        
    def evaluate(self) -> dict:
        self.model.eval()
        total_loss = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for frames, rppg_sigs, audio_feats, labels in tqdm(self.val_loader, desc="Evaluating"):
                frames = frames.to(self.device)
                rppg_sigs = rppg_sigs.to(self.device)
                audio_feats = audio_feats.to(self.device)
                labels = labels.to(self.device)
                
                with torch.cuda.amp.autocast(enabled=(self.device == 'cuda')):
                    outputs = self.model(frames, rppg_sigs, audio_feats)
                    loss = self.criterion(outputs, labels)
                    
                total_loss += loss.item()
                
                preds = outputs.cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
                
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        pred_classes = (all_preds > 0.5).astype(int)
        
        metrics = {
            'loss': total_loss / len(self.val_loader),
            'accuracy': accuracy_score(all_labels, pred_classes),
            'precision': precision_score(all_labels, pred_classes, zero_division=0),
            'recall': recall_score(all_labels, pred_classes, zero_division=0),
            'f1': f1_score(all_labels, pred_classes, zero_division=0)
        }
        
        # ROC AUC requires both classes in the ground truth
        try:
            metrics['roc_auc'] = roc_auc_score(all_labels, all_preds)
        except ValueError:
            metrics['roc_auc'] = 0.0
            
        return metrics

    def train(self, epochs: int = 40, save_dir: str = 'saved_models'):
        os.makedirs(save_dir, exist_ok=True)
        best_auc = 0.0
        patience_counter = 0
        early_stopping_patience = 7
        
        for epoch in range(epochs):
            logger.info(f"--- Epoch {epoch+1}/{epochs} ---")
            
            train_loss = self.train_epoch()
            val_metrics = self.evaluate()
            
            logger.info(f"Train Loss: {train_loss:.4f}")
            logger.info(f"Val Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1']:.4f} | AUC: {val_metrics['roc_auc']:.4f}")
            
            # LR Scheduler steps on AUC (we want to maximize it)
            current_auc = val_metrics['roc_auc']
            self.scheduler.step(current_auc)
            
            if current_auc > best_auc:
                best_auc = current_auc
                patience_counter = 0
                
                save_path = os.path.join(save_dir, 'best_model.pth')
                torch.save(self.model.state_dict(), save_path)
                logger.info(f"Saved new best model to {save_path}")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    logger.info("Early stopping triggered. Training stopped.")
                    break
