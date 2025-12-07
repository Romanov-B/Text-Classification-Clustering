import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import torch.nn as nn
from sklearn.metrics import  accuracy_score, f1_score, classification_report
import spacy
from pathlib import Path
from helper_functions import create_custom_tab_colormap as my_colormap
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from matplotlib.lines import Line2D

class PosClassificationTrainer:
    def __init__(self, model, train_loader, val_loader, model_optimizer, heads_optimizer, scheduler, device=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model_optimizer = model_optimizer
        self.heads_optimizer = heads_optimizer
        self.scheduler = scheduler
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # Training history - expanded to track both losses
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_f1': [], 'val_f1': [],
            'sentence_loss': [], 'pos_loss': []  # Track both loss components
        }

    def setup_optimizer_scheduler(self, warmup_steps=100, training_steps=200):
        """Setup optimizer and learning rate scheduler"""
        self.scheduler = self.scheduler(
            self.model_optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=training_steps
        )

    def train_epoch(self, loss_alpha=0.5):
        """Train for one epoch with dual loss"""
        self.model.train()
        total_loss = 0
        total_sentence_loss = 0
        total_pos_loss = 0
        all_preds = []
        all_labels = []
        all_embeddings = []

        train_bar = tqdm(self.train_loader, desc='Training')
        for batch_idx, batch in enumerate(train_bar):
            
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            pos_labels = batch['annotation_labels'].to(self.device)

            # Zero gradients
            self.model_optimizer.zero_grad()
            self.heads_optimizer.zero_grad()

            # Forward pass
            output = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits_cls = output['sentence_logits']
            logits_pos = output['pos_logits']  # Assuming this key exists
            all_embeddings.extend(output['LLM_Embeddings'].cpu().detach().numpy())
            
            # Calculate both losses
            sentence_loss = nn.CrossEntropyLoss()(logits_cls, labels)
            pos_loss = calculate_pos_loss(logits_pos, pos_labels)
            
            # Combined loss
            loss = loss_alpha * sentence_loss + (1 - loss_alpha) * pos_loss

            # Backward pass
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.model_optimizer.step()
            self.heads_optimizer.step()
            self.scheduler.step()

            # Update metrics
            total_loss += loss.item()
            total_sentence_loss += sentence_loss.item()
            total_pos_loss += pos_loss.item()
            
            preds = torch.argmax(logits_cls, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Update progress bar
            train_bar.set_postfix({
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}',
                'total_loss': f'{loss.item():.4f}',
                'sent_loss': f'{sentence_loss.item():.4f}',
                'pos_loss': f'{pos_loss.item():.4f}'
            })

        # Calculate epoch metrics
        epoch_loss = total_loss / len(self.train_loader)
        epoch_sentence_loss = total_sentence_loss / len(self.train_loader)
        epoch_pos_loss = total_pos_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels, all_embeddings, epoch_sentence_loss, epoch_pos_loss

    def validate_epoch(self, loss_alpha=0.5):
        """Validate for one epoch with dual loss tracking"""
        self.model.eval()
        total_loss = 0
        total_sentence_loss = 0
        total_pos_loss = 0
        all_preds = []
        all_labels = []
        all_embeddings = []

        with torch.no_grad():
            val_bar = tqdm(self.val_loader, desc='Validation')
            for batch in val_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                pos_labels = batch['annotation_labels'].to(self.device)

                # Forward pass
                output = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits_cls = output['sentence_logits']
                logits_pos = output['pos_logits']
                all_embeddings.extend(output['LLM_Embeddings'].cpu().detach().numpy())

                # Calculate both losses
                sentence_loss = nn.CrossEntropyLoss()(logits_cls, labels)
                pos_loss = calculate_pos_loss(logits_pos, pos_labels)
                
                # Combined loss
                loss = loss_alpha * sentence_loss + (1 - loss_alpha) * pos_loss

                total_loss += loss.item()
                total_sentence_loss += sentence_loss.item()
                total_pos_loss += pos_loss.item()

                # Get predictions
                preds = torch.argmax(logits_cls, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                val_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'sent_loss': f'{sentence_loss.item():.4f}',
                    'pos_loss': f'{pos_loss.item():.4f}'
                })

        # Calculate metrics
        epoch_loss = total_loss / len(self.val_loader)
        epoch_sentence_loss = total_sentence_loss / len(self.val_loader)
        epoch_pos_loss = total_pos_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels, all_embeddings, epoch_sentence_loss, epoch_pos_loss

    def train(self, epochs=3, warmup_epochs=1, loss_alpha=0.5, save_best=True, save_period=5, out_mode="best"):
        """Main training loop with dual objective"""
        self.epochs = epochs

        # Setup optimizer
        warmup_steps = len(self.train_loader) * warmup_epochs
        training_steps = len(self.train_loader) * self.epochs
        self.setup_optimizer_scheduler(warmup_steps=warmup_steps, training_steps=training_steps)

        print(f"\nStarting POS-enhanced training for {epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Train batches: {len(self.train_loader)}, Val batches: {len(self.val_loader)}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"Loss alpha (sentence weight): {loss_alpha}")

        selected_val_f1 = 0
        selected_epoch = 0
        best_val_f1 = 0
        best_epoch = 0
        selected_model_state = None
        
        # Directory setup (similar to contrastive trainer)
        train_path = Path('Models/TMP')
        train_path.mkdir(parents=True, exist_ok=True)
        
        # File cleanup handling
        # Check if directory has contents
        allowed_extensions=['.png', '.pth']
        dir_path = train_path
        
        # Get all items in directory
        all_items = list(dir_path.iterdir())
        files = [item for item in all_items if item.is_file()]
        directories = [item for item in all_items if item.is_dir()]
        
        # Check conditions for cleanup
        should_clean = (
            len(directories) == 0 and  # No subdirectories
            len(files) > 0 and  # Has files
            all(file.suffix.lower() in allowed_extensions for file in files)  # All files are allowed types
        )
        
        if should_clean:
            print(f"🧹 Cleaning {dir_path} (contains only {allowed_extensions} files)")
            try:
                for file_path in files:
                    file_path.unlink()  # Delete each file
                print(f"✅ Deleted {len(files)} files")
            except Exception as e:
                print(f"❌ Error cleaning directory: {e}")
        else:
            # Print what's preventing cleanup
            if directories:
                print(f"⚠️  Skipping cleanup - directory contains subdirectories: {[d.name for d in directories]}")
            elif files:
                other_files = [f.name for f in files if f.suffix.lower() not in allowed_extensions]
                if other_files:
                    print(f"⚠️  Skipping cleanup - directory contains other file types: {other_files}")

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)

            # Train with dual loss
            train_loss, train_acc, train_f1, train_preds, train_labels, train_embeddings, sent_loss, pos_loss = self.train_epoch(loss_alpha=loss_alpha)
            
            # Print train results
            print(f"Train Loss - Total: {train_loss:.4f}, Sent: {sent_loss:.4f}, POS: {pos_loss:.4f}")
            print(f"Train Acc: {train_acc:.4f}, F1: {train_f1:.4f}")

            
            self.save_embedding_visualization(np.array(train_embeddings), 
                                                np.array(train_labels), 
                                                np.array(train_preds), 
                                                epoch+1, 
                                                dataset_type='train')
            
            # Validate with dual loss
            val_loss, val_acc, val_f1, val_preds, val_labels, val_embeddings, val_sent_loss, val_pos_loss = self.validate_epoch(loss_alpha=loss_alpha)

            # Print validation results
            print(f"Val Loss - Total: {val_loss:.4f}, Sent: {val_sent_loss:.4f}, POS: {val_pos_loss:.4f}")
            print(f"Val Acc: {val_acc:.4f}, F1: {val_f1:.4f}")

            self.save_embedding_visualization(np.array(val_embeddings), 
                                              np.array(val_labels), 
                                              np.array(val_preds), 
                                              epoch+1, 
                                              dataset_type='val')

            # Combined embeddings
            combined_embeddings = np.concatenate([train_embeddings, val_embeddings], axis=0)
            combined_labels = np.concatenate([train_labels, val_labels], axis=0)
            combined_preds = np.concatenate([train_preds, val_preds], axis=0)
            self.save_embedding_visualization(combined_embeddings, 
                                              combined_labels, 
                                              combined_preds, 
                                              epoch+1, 
                                              dataset_type='combined')
            

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['train_f1'].append(train_f1)
            self.history['val_f1'].append(val_f1)
            self.history['sentence_loss'].append(sent_loss)
            self.history['pos_loss'].append(pos_loss)

            # Save model logic (similar to contrastive trainer)
            if val_f1 >= best_val_f1:
                if out_mode == "best":
                    selected_val_f1 = val_f1
                    selected_epoch = epoch + 1
                    selected_model_state = self.model.state_dict().copy()
                best_val_f1 = val_f1
                best_epoch = epoch + 1
                print(f"New best model! Val F1: {val_f1:.4f}")
                
                if save_best:
                    save_path = train_path / 'best.pth'
                    self.save_model(model=self.model, file_path=save_path)
                    print(f"💾 Saved best model at epoch {epoch+1}")
                
            if out_mode == "last":
                selected_val_f1 = val_f1
                selected_epoch = epoch + 1
                selected_model_state = self.model.state_dict().copy()
                
            if (epoch + 1) % save_period == 0:
                save_path = train_path / f'epoch_{epoch+1}.pth'
                self.save_model(model=self.model, file_path=save_path)
                print(f"💾 Saved checkpoint at epoch {epoch+1}")

        # Load best model
        if selected_model_state:
            print(f"Best validation model was found on epoch {best_epoch} with Val F1: {best_val_f1}")
            self.model.load_state_dict(selected_model_state)
            print(f"\nLoaded selected model on epoch {selected_epoch} with Val F1: {selected_val_f1:.4f}")
        
        return self.history

    def save_model(self, model, file_path):
        """Save model state"""
        torch.save({
            'model_state_dict': model.state_dict(),
            'classifier_config': {
                'dropout_rate': 0.3
            }
        }, file_path)
        
    def save_embedding_visualization(self, embeddings, labels, predictions, epoch, dataset_type='train'):
        """Save embedding visualization to disk without displaying"""
        # Create visualization directory
        vis_dir = Path('Models/TMP')
        vis_dir.mkdir(exist_ok=True)
        
        # Reduce dimensionality for visualization
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(embeddings)
        explained_variance = pca.explained_variance_ratio_.sum()
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Prep colormaps
        unique_preds_num = len(np.unique(predictions))
        unique_labels_num = len(np.unique(labels))
        
        preds_cm = my_colormap(unique_preds_num) 
        truth_cm = my_colormap(unique_labels_num)
        
        # Plot 1: Predicted labels
        scatter1 = axes[0, 0].scatter(
            embeddings_2d[:, 0], embeddings_2d[:, 1],
            c=predictions, cmap=preds_cm, alpha=0.7, s=50
        )
        axes[0, 0].set_title('Predicted Labels', fontsize=14)
        axes[0, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})')
        axes[0, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})')
        plt.colorbar(scatter1, ax=axes[0, 0])
        
        # Plot 2: True labels
        scatter2 = axes[0, 1].scatter(
            embeddings_2d[:, 0], embeddings_2d[:, 1],
            c=labels, cmap=truth_cm, alpha=0.7, s=50
        )
        axes[0, 1].set_title(f'True Labels\nExplained Variance: {explained_variance:.3f}', fontsize=14)
        axes[0, 1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})')
        axes[0, 1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})')
        plt.colorbar(scatter2, ax=axes[0, 1])
        
        # Plot 3: Correct vs incorrect predictions
        correct = predictions == labels
        colors = np.where(correct, 'green', 'red')
        axes[1, 0].scatter(
            embeddings_2d[:, 0], embeddings_2d[:, 1],
            c=colors, alpha=0.7, s=50
        )
        axes[1, 0].set_title('Correct (Green) vs Incorrect (Red)', fontsize=14)
        axes[1, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})')
        axes[1, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})')
        
        # Add legend
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green', 
                markersize=8, label='Correct'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                markersize=8, label='Incorrect')
        ]
        axes[1, 0].legend(handles=legend_elements)
        
        # Plot 4: Metrics summary
        axes[1, 1].axis('off')
        accuracy = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, average='weighted')
        
        metrics_text = (
            f"Epoch {epoch} - {dataset_type.upper()}\n\n"
            f"Accuracy: {accuracy:.4f}\n"
            f"F1 Score: {f1:.4f}\n"
            f"Samples: {len(labels)}\n"
            f"Embedding Dim: {embeddings.shape[1]}\n"
            f"PCA Explained: {explained_variance:.3f}"
        )
        axes[1, 1].text(0.05, 0.95, metrics_text, transform=axes[1, 1].transAxes,
                    verticalalignment='top', fontsize=12,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle(f'Embedding Space - Epoch {epoch} ({dataset_type})', fontsize=16)
        plt.tight_layout()
        
        # Save figure
        filename = vis_dir / f'embeddings_{dataset_type}_epoch_{epoch:03d}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close(fig)  # Important: close figure to free memory
        
        print(f"✅ Saved visualization: {filename}")
        
def calculate_pos_loss(pos_logits, pos_labels, attention_mask=None, ignore_index=-100):
    """
    Simplified POS loss that ensures shape compatibility
    """
    batch_size, pos_seq_len, num_pos_tags = pos_logits.shape
    
    # Ensure pos_labels matches pos_logits sequence length
    if pos_labels.shape[1] != pos_seq_len:
        # Truncate or pad pos_labels to match pos_logits
        if pos_labels.shape[1] > pos_seq_len:
            pos_labels = pos_labels[:, :pos_seq_len]  # Truncate
        else:
            # Pad with ignore_index
            padding = torch.full((batch_size, pos_seq_len - pos_labels.shape[1]), 
                               ignore_index, device=pos_labels.device)
            pos_labels = torch.cat([pos_labels, padding], dim=1)
    
    # Flatten both tensors
    pos_logits_flat = pos_logits.reshape(-1, num_pos_tags)
    pos_labels_flat = pos_labels.reshape(-1)
    
    # Create mask
    if attention_mask is not None:
        mask_flat = attention_mask.reshape(-1).bool()
        valid_mask = mask_flat & (pos_labels_flat != ignore_index)
    else:
        valid_mask = pos_labels_flat != ignore_index
    
    if valid_mask.sum() == 0:
        return torch.tensor(0.0, device=pos_logits.device, requires_grad=True)
    
    valid_logits = pos_logits_flat[valid_mask]
    valid_labels = pos_labels_flat[valid_mask]
    
    pos_loss_fn = nn.CrossEntropyLoss()
    return pos_loss_fn(valid_logits, valid_labels)