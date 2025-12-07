import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

class ContrastiveClassifierTrainer:
    def __init__(self, model, train_loader, val_loader, device=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Initialize contrastive loss
        self.contrastive_loss_fn = ContrastiveLoss(margin=0.0, distance_metric='euclidean')

        # Training history
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_f1': [], 'val_f1': [],
            'contrastive_loss': [], 'classification_loss': []
        }

    def setup_optimizer_scheduler(self, learning_rate=2e-5, warmup_steps=100):
        """Setup optimizer and learning rate scheduler"""
        # Separate parameters for LLM and classifier
        llm_params = []
        classifier_params = []
        
        for name, param in self.model.named_parameters():
            if 'LLM' in name:
                llm_params.append(param)
            else:
                classifier_params.append(param)

        # Different learning rates for LLM and classifier
        optimizer_grouped_parameters = [
            {'params': llm_params, 'lr': learning_rate/10},                     # Lower LR for LLM
            {'params': classifier_params, 'lr': learning_rate}
        ]

        self.optimizer = AdamW(optimizer_grouped_parameters, weight_decay=0.01)
        
        # Learning rate scheduler
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=len(self.train_loader) * self.epochs
        )

    def normalize_embeddings(self, embeddings):
        """Extract normalized embeddings from the model"""
        
        # Normalize embeddings for contrastive learning
        embeddings = F.normalize(embeddings, p=2, dim=1)
        return embeddings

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
        
        anchor_embeddings = embeddings[paired_indices]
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

        train_bar = tqdm(self.train_loader, desc='Training')
        for batch_idx, batch in enumerate(train_bar):
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            model_output = self.model(input_ids=input_ids, attention_mask=attention_mask)

            # Get embeddings for contrastive learning
            embeddings = model_output['LLM_Embeddings']
            embeddings = self.normalize_embeddings(embeddings)
            
            # Get classification logits
            logits = model_output['sentence_logits']

            # Calculate classification loss
            classification_loss = nn.CrossEntropyLoss()(logits, labels)
            
            # Calculate contrastive loss
            anchor_emb, positive_emb, pair_labels = self.create_contrastive_pairs(embeddings, labels)
            
            if anchor_emb is not None:
                contrastive_loss = self.contrastive_loss_fn(anchor_emb, positive_emb, pair_labels)
                
                # Combined loss
                loss = (1 - contrastive_weight) * classification_loss + contrastive_weight * contrastive_loss
                
                total_contrastive_loss += contrastive_loss.item()
            else:
                # If no pairs were created (batch too small), use only classification loss
                loss = classification_loss
                contrastive_loss = torch.tensor(0.0).to(self.device)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()

            # Update metrics
            total_loss += loss.item()
            total_classification_loss += classification_loss.item()
            
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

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

        return epoch_loss, epoch_acc, epoch_f1, epoch_contrastive_loss, epoch_classification_loss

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
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask)['sentence_logits']

                # Calculate loss
                loss = nn.CrossEntropyLoss()(logits, labels)
                total_loss += loss.item()

                # Get predictions
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                val_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Calculate metrics
        epoch_loss = total_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels

    def train(self, epochs=3, learning_rate=2e-5, contrastive_weight=0.3):
        """Main training loop with contrastive learning"""
        self.epochs = epochs

        # Setup optimizer
        self.setup_optimizer_scheduler(learning_rate=learning_rate)

        print(f"Starting contrastive training for {epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Train batches: {len(self.train_loader)}, Val batches: {len(self.val_loader)}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print(f"Learning rate: {learning_rate}")
        print(f"Contrastive weight: {contrastive_weight}")

        best_val_f1 = 0
        best_model_state = None

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)

            # Train with contrastive learning
            train_loss, train_acc, train_f1, cont_loss, cls_loss = self.train_epoch(contrastive_weight)

            # Validate
            val_loss, val_acc, val_f1, val_preds, val_labels = self.validate_epoch()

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
            print(f"Train - Total: {train_loss:.4f}, Cls: {cls_loss:.4f}, Cont: {cont_loss:.4f}")
            print(f"Train Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")

            # Save best model
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model_state = self.model.state_dict().copy()
                print(f"New best model! Val F1: {val_f1:.4f}")

        # Load best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)
            print(f"\nLoaded best model with Val F1: {best_val_f1:.4f}")

        return self.history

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
        """
        if self.distance_metric == 'euclidean':
            distance = F.pairwise_distance(output1, output2, p=2)
        elif self.distance_metric == 'cosine':
            # Cosine distance: 1 - cosine_similarity
            distance = 1 - F.cosine_similarity(output1, output2)
        else:
            raise ValueError("distance_metric must be 'euclidean' or 'cosine'")
        
        # Contrastive loss calculation
        loss_similar = label * torch.pow(distance, 2)
        loss_dissimilar = (1 - label) * torch.pow(torch.clamp(self.margin - distance, min=0.0), 2)
        
        loss = torch.mean(loss_similar + loss_dissimilar)
        return loss