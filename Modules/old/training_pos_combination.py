import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import torch.nn as nn
from sklearn.metrics import  accuracy_score, f1_score, classification_report
import spacy

class PosClassifficationTrainer:
    def __init__(self, model, train_loader, val_loader, batch_size=16, num_workers = 2, device=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.batch_size = batch_size
        self.num_workers = num_workers

        # Training history
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_f1': [], 'val_f1': []
        }

    def setup_optimizer_scheduler(self, learning_rate=2e-5, warmup_steps=100):
        """Setup optimizer and learning rate scheduler"""
        # Optimizer with weight decay
        no_decay = ['bias', 'LayerNorm.weight']
        optimizer_grouped_parameters = [
            {
                'params': [p for n, p in self.model.named_parameters()
                          if not any(nd in n for nd in no_decay)],
                'weight_decay': 0.01
            },
            {
                'params': [p for n, p in self.model.named_parameters()
                          if any(nd in n for nd in no_decay)],
                'weight_decay': 0.0
            }
        ]

        self.optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)

        # Learning rate scheduler
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=len(self.train_loader) * self.epochs
        )

    def train_epoch(self, loss_alpha = 0.5):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []

        train_bar = tqdm(self.train_loader, desc='Training')
        for batch in train_bar:
            #print(len(batch))
            # Move batch to device
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)
            pos_labels = batch['annotation_labels'].to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits_cls = logits['sentence_logits']
            logits_pos = logits['']    # pos logits
            #logits_mask = logits['attention_mask']


            # Calculate loss
            loss_fn = nn.CrossEntropyLoss()
            #print(logits)
            
            # Calculate both losses
            sent_loss = loss_fn(logits_cls, labels)
            pos_loss = calculate_pos_loss(logits_pos, pos_labels)

            # COMBINE LOSSES before backward
            total_batch_loss = loss_alpha * sent_loss + (1 - loss_alpha) * pos_loss

            # Backward pass
            total_batch_loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()

            # Update metrics
            total_loss += total_batch_loss.item()
            
            preds = torch.argmax(logits_cls, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Update progress bar
            train_bar.set_postfix({
                'sent_loss': f'{sent_loss.item():.4f}',
                'pos_loss': f'{pos_loss.item():.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
            })

        # Calculate epoch metrics
        epoch_loss = total_loss / len(self.train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        return epoch_loss, epoch_acc, epoch_f1

    def validate_epoch(self):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            val_bar = tqdm(self.val_loader, desc='Validation')
            for batch in val_bar:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                # Forward pass
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits_cls = logits['sentence_logits']

                # Calculate loss
                loss_fn = nn.CrossEntropyLoss()
                loss = loss_fn(logits_cls, labels)
                total_loss += loss.item()

                # Get predictions
                preds = torch.argmax(logits_cls, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

                val_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Calculate metrics
        epoch_loss = total_loss / len(self.val_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')

        return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels

    def train(self, epochs=3, learning_rate=2e-5):
        """Main training loop"""
        self.epochs = epochs

        # Setup optimizer
        self.setup_optimizer_scheduler(learning_rate=learning_rate)

        print(f"Starting training for {epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Train samples: {len(self.train_loader)}, Val samples: {len(self.val_loader)}")
        print(f"Learning rate: {learning_rate}")

        best_val_f1 = 0
        best_model_state = None
        self.nlp = spacy.load("en_core_web_sm")
        self.tags = self.nlp.get_pipe('tagger').labels
        self.num_tags = len(self.tags)

        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)

            # Train
            train_loss, train_acc, train_f1 = self.train_epoch()

            # Validate
            val_loss, val_acc, val_f1, val_preds, val_labels = self.validate_epoch()

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            self.history['train_f1'].append(train_f1)
            self.history['val_f1'].append(val_f1)

            # Print epoch results
            print(f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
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