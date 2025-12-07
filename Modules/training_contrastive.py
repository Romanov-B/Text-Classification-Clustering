import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from helper_functions import create_custom_tab_colormap as my_colormap
from matplotlib.lines import Line2D

class ContrastiveClassifierTrainer:
    def __init__(self, model, train_loader, val_loader, model_optimizer, heads_optimizer, scheduler, 
                 contrastive_metric = 'euclidean', contrastive_margin = 0.3, device=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model_optimizer = model_optimizer
        self.heads_optimizer = heads_optimizer
        self.scheduler = scheduler
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

        # Initialize contrastive loss
        self.contrastive_loss_fn = ContrastiveLoss(margin=contrastive_margin, distance_metric=contrastive_metric)

        # Training history
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_f1': [], 'val_f1': [],
            'contrastive_loss': [], 'classification_loss': []
        }

    def setup_optimizer_scheduler(self, warmup_steps=100, training_steps=200):
        """Setup optimizer and learning rate scheduler"""
        self.scheduler = self.scheduler(
            self.model_optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=training_steps                                   #len(self.train_loader) * self.epochs
        )

    def create_contrastive_pairs(self, embeddings, labels):
        """Create positive and negative pairs for contrastive learning"""
        batch_size = embeddings.size(0)
        
        anchor_indices = []
        paired_indices = []
        pair_labels = []
        
        for i in range(batch_size):
            for j in range(i + 1, batch_size):
                anchor_indices.append(i)
                paired_indices.append(j)
                pair_labels.append(1.0 if labels[i] == labels[j] else 0.0)          # 1 if same class, 0 if different class
        
        if not anchor_indices:                                                      # No pairs created
            return None, None, None
        
        anchor_embeddings = embeddings[anchor_indices]
        paired_embeddings = embeddings[paired_indices]
        pair_labels = torch.tensor(pair_labels, dtype=torch.float32).to(self.device)
        
        return anchor_embeddings, paired_embeddings, pair_labels

    def train_epoch(self, contrastive_weight=0.3):
        """Train for one epoch with contrastive learning"""
        self.model.train()
        total_loss = 0
        total_contrastive_loss = 0
        total_classification_loss = 0
        all_preds = []
        all_labels = []
        all_embeddings = []

        train_bar = tqdm(self.train_loader, desc='Training')
        for batch_idx, batch in enumerate(train_bar):
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Zero gradients
            self.model_optimizer.zero_grad()
            self.heads_optimizer.zero_grad()

            model_output = self.model(input_ids=input_ids, attention_mask=attention_mask)

            # Get embeddings for contrastive learning
            embeddings = model_output['LLM_Embeddings']
                
            # Get classification logits
            logits = model_output['sentence_logits']

            # Calculate classification loss
            classification_loss = nn.CrossEntropyLoss()(logits, labels)
            
            # Calculate contrastive loss
            anchor_emb, positive_emb, pair_labels = self.create_contrastive_pairs(embeddings.detach(), labels)
            
            if anchor_emb is not None:
                contrastive_loss = self.contrastive_loss_fn(anchor_emb, positive_emb, pair_labels)
                
                # Combined loss
                loss = (1 - contrastive_weight) * classification_loss + contrastive_weight * contrastive_loss
                
                total_contrastive_loss += contrastive_loss.item()
            else:
                print("no pairs found, using classification loss only")
                # If no pairs were created (batch too small), use only classification loss
                loss = classification_loss
                contrastive_loss = torch.tensor(0.0).to(self.device)
            
            # Backward pass
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.model_optimizer.step()
            self.heads_optimizer.step()
            self.scheduler.step()

            # Update metrics
            total_loss += loss.item()
            total_classification_loss += classification_loss.item()
            
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_embeddings.extend(embeddings.cpu().detach().numpy())

            # Update progress bar
            postfix = {
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}',
                'total_loss': f'{loss.item():.4f}',
                'cls_loss': f'{classification_loss.item():.4f}',
            }
            if anchor_emb is not None:
                postfix['cont_loss'] = f'{contrastive_loss.item():.4f}'
                
            train_bar.set_postfix(postfix)

        # Calculate epoch metrics
        epoch_loss = total_loss / len(self.train_loader)
        epoch_contrastive_loss = total_contrastive_loss / len(self.train_loader)
        epoch_classification_loss = total_classification_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels, all_embeddings, epoch_contrastive_loss, epoch_classification_loss

    def validate_epoch(self):
        """Validate for one epoch (standard classification)"""
        self.model.eval()
        
        total_loss = 0
        all_preds = []
        all_labels = []
        all_embeddings = []

        with torch.no_grad():
            val_bar = tqdm(self.val_loader, desc='Validation')
            for batch in val_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                output = self.model(input_ids=input_ids, attention_mask=attention_mask)

                logits = output['sentence_logits']

                embeddings = output['LLM_Embeddings']

                # Calculate loss
                loss = nn.CrossEntropyLoss()(logits, labels)
                total_loss += loss.item()

                # Get predictions
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_embeddings.extend(embeddings.cpu().detach().numpy())

                val_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Calculate metrics
        epoch_loss = total_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels, all_embeddings

    def train(self, epochs=3, warmup_epochs = 1, contrastive_weight=0.3, save_best = True, save_period = 5, out_mode="best"):
        """Main training loop with contrastive learning"""
        self.epochs = epochs

        # Setup optimizer
        warmup_steps = len(self.train_loader) * warmup_epochs
        training_steps = len(self.train_loader) * self.epochs
        self.setup_optimizer_scheduler(warmup_steps=warmup_steps, training_steps=training_steps)

        print(f"\nStarting contrastive training for {epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Train batches: {len(self.train_loader)}, Val batches: {len(self.val_loader)}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"Contrastive weight: {contrastive_weight}")

        selected_val_f1 = 0
        selected_epoch = 0
        best_val_f1 = 0
        best_epoch = 0
        selected_model_state = None
        # Data directory
        train_path = Path('Models/TMP')
        train_path.mkdir(parents=True, exist_ok=True)  # ✅ Create directory first
        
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
        
        # Epoch iterating
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)

            # Train with contrastive learning
            train_loss, train_acc, train_f1, train_preds, train_labels, train_embeddings, cont_loss, cls_loss = self.train_epoch(contrastive_weight = contrastive_weight)
            self.save_embedding_visualization(np.array(train_embeddings), 
                                              np.array(train_labels), 
                                              np.array(train_preds), 
                                              epoch+1, 
                                              dataset_type='train')
            
            # Validate
            val_loss, val_acc, val_f1, val_preds, val_labels, val_embeddings = self.validate_epoch()
            self.save_embedding_visualization(np.array(val_embeddings), 
                                              np.array(val_labels), 
                                              np.array(val_preds), 
                                              epoch+1, 
                                              dataset_type='val')
            
            # Combined embeddings
            combined_embeddings = np.concatenate([train_embeddings, val_embeddings], axis=0)
            combined_labels = np.concatenate([train_labels, val_labels], axis=0)
            combined_preds = np.concatenate([train_preds, val_preds], axis=0)
            self.save_embedding_visualization(combined_embeddings, combined_labels, combined_preds, epoch+1, dataset_type='combined')

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['train_f1'].append(train_f1)
            self.history['val_f1'].append(val_f1)
            self.history['contrastive_loss'].append(cont_loss)
            self.history['classification_loss'].append(cls_loss)

            # Print epoch results
            print(f"Train Loss - Total: {train_loss:.4f}, Cls: {cls_loss:.4f}, Cont: {cont_loss:.4f}")
            print(f"Train Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")

            # Save best model
            if val_f1 >= best_val_f1:
                if out_mode == "best":
                    selected_val_f1 = val_f1
                    selected_epoch = epoch + 1
                    selected_model_state = self.model.state_dict().copy()
                best_val_f1 = val_f1
                best_epoch = epoch+1
                print(f"New best model! Val F1: {val_f1:.4f}")
                #Save best model
                if save_best:
                    save_path = Path(train_path/'best.pth')
                    self.save_model(model=self.model, file_path=save_path)
                    print(f"💾 Saved best model at epoch {epoch+1}")
                
            if out_mode == "last":
                selected_val_f1 = val_f1
                selected_epoch = epoch + 1
                selected_model_state = self.model.state_dict().copy()
                print(f"New model! Val F1: {val_f1:.4f}")
            if (epoch + 1) % save_period == 0:
                save_path = Path(train_path) / f'epoch_{epoch+1}.pth'
                self.save_model(model=self.model, file_path=save_path)
                print(f"💾 Saved checkpoint at epoch {epoch+1}")

        # Load best model
        if selected_model_state:
            print(f"Best validation model was found on epoch {best_epoch} with Val F1: {best_val_f1}")
            self.model.load_state_dict(selected_model_state)
            print(f"\nLoaded selected model on epoch {selected_epoch} with Val F1: {selected_val_f1:.4f}")
        return self.history

    def save_model(self, model, file_path):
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

class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss function
    Based on: http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
    """
    
    def __init__(self, margin=1.0, distance_metric='euclidean'):
        """
        Args:
            margin: Margin for contrastive loss
            distance_metric: 'euclidean' or 'cosine'
        """
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
        self.distance_metric = distance_metric
        
    def forward(self, output1, output2, label):
        """
        Args:
            output1: Embeddings from first input (batch_size, embedding_dim)
            output2: Embeddings from second input (batch_size, embedding_dim)
            label: 1 for similar pairs, 0 for dissimilar pairs (batch_size,)
              
        Note: Automatically normalizes embeddings for cosine distance,
              but preserves original magnitudes for Euclidean distance.
        """
        if self.distance_metric == 'euclidean':
            distance = F.pairwise_distance(output1, output2, p=2)
        elif self.distance_metric == 'cosine':
            # Cosine distance: 1 - cosine_similarity
            output1 = F.normalize(output1, p=2, dim=1)
            output2 = F.normalize(output2, p=2, dim=1)
            distance = 1 - F.cosine_similarity(output1, output2)
        else:
            raise ValueError("distance_metric must be 'euclidean' or 'cosine'")
        
        # Contrastive loss calculation
        loss_similar = label * torch.pow(distance, 2)
        loss_dissimilar = (1 - label) * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)
        
        loss = torch.mean(loss_similar + loss_dissimilar)
        return loss