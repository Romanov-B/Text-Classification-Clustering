import torch
from torch.utils.data import Dataset
import numpy as np
from collections import Counter

class BalancedSubsetDataset(Dataset):
    def __init__(self, original_dataset, n_per_class=100, random_seed=42):
        self.original_dataset = original_dataset
        self.n_per_class = n_per_class
        self.rng = np.random.default_rng(random_seed)
        
        # Check if it's a Subset from random_split
        if hasattr(original_dataset, 'indices'):                # It's a Subset
            self.working_indices = original_dataset.indices     # The actual split indices
            self.base_dataset = original_dataset.dataset        # The full dataset
            is_subset = True
        else:                                                   # It's a regular Dataset
            self.working_indices = range(len(original_dataset))
            self.base_dataset = original_dataset
            is_subset = False

        if hasattr(original_dataset, 'combined_vocab_size'):
            self.combined_vocab_size = original_dataset.combined_vocab_size

        # Check if base dataset has POS tagging enabled
        self.has_pos = hasattr(self.base_dataset, 'include_pos') and self.base_dataset.include_pos
        
        # Group indices by class USING ONLY THE SUBSET INDICES
        all_numerical_labels = self.base_dataset.numerical_labels

        # Initialize empty lists for each class
        class_indices = {}
        unique_classes = torch.unique(all_numerical_labels)
        for class_id in unique_classes:
            class_indices[int(class_id)] = []

        for idx in self.working_indices:
            # Access label from the base dataset
            label = self.base_dataset.numerical_labels[idx]
            
            # Convert to Python scalar if it's a tensor
            if torch.is_tensor(label):
                label = label.item()
            elif isinstance(label, np.generic):
                label = label.item()  # Handle numpy scalars too
            class_indices[label].append(idx)

        # Calculate class distribution for this specific subset
        subset_labels = [self.base_dataset.numerical_labels[i].item() for i in self.working_indices]
        class_counts = Counter(subset_labels)
        print(f"Subset class distribution: {class_counts}")

        # Randomly sample from each class (within the subset)
        self.selected_indices = []

        for class_label, indices in class_indices.items():
            if len(indices) >= n_per_class:
                selected = self.rng.choice(indices, n_per_class, replace=False)
            else:
                print(f"Warning: Class {class_label} has only {len(indices)} samples in subset, using all")
                selected = indices
            self.selected_indices.extend(selected)

        # Shuffle the selected indices
        self.rng.shuffle(self.selected_indices)

        print(f"Created balanced subset with {len(self.selected_indices)} samples")
        for selected_class in unique_classes:
            print(f"Class {selected_class} ({self.base_dataset.reverse_map[selected_class.item()]}): {sum(1 for idx in self.selected_indices if self.base_dataset.numerical_labels[idx] == selected_class)}")
        if self.has_pos:
            print("POS tagging: ENABLED (dataset includes POS labels)")
        else:
            print("POS tagging: DISABLED")

    def __len__(self):
        return len(self.selected_indices)

    def __getitem__(self, idx):
        original_idx = self.selected_indices[idx]
        # Get item from the base dataset using the original index
        return self.base_dataset[original_idx]

    def get_class_distribution(self):
        labels = [self.base_dataset.numerical_labels[i] for i in self.selected_indices]
        return Counter(labels)

    @property
    def texts(self):
        return [self.base_dataset.requirements[i] for i in self.selected_indices]

    @property
    def labels(self):
        return [self.base_dataset.labels[i] for i in self.selected_indices]

    def get_raw_text(self, idx):
        original_idx = self.selected_indices[idx]
        return (self.base_dataset.requirements[original_idx],
                self.base_dataset.labels[original_idx])
    
    def get_pos_tag_map(self):
        """Get POS tag mapping from base dataset if available"""
        if hasattr(self.base_dataset, 'get_pos_tag_map'):
            return self.base_dataset.get_pos_tag_map()
        return None

    @property
    def include_pos(self):
        """Check if POS tagging is enabled"""
        return self.has_pos


def collate_fn(batch):
    """
    Collate function for rigid dataset structure:
    - Always 7 elements: (input_ids, attention_mask, num_label, raw_text, text_label, pos_labels, annotation_labels)
    - pos_labels and annotation_labels can be None if not available
    """

    orig_ids = np.array([item[0] for item in batch])
    input_ids = torch.stack([item[1] for item in batch])
    attention_mask = torch.stack([item[2] for item in batch])
    num_labels = torch.stack([item[3] for item in batch])
    raw_texts = [item[4] for item in batch]
    raw_labels = [item[5] for item in batch]
    
    hasPos = batch[0][6] is not None         # Check if POS labels are not None
    #print(hasPos)
    hasAnnotation = batch[0][7] is not None  # Check if annotation labels are not None
    #print(hasAnnotation)
    
    # Handle optional components
    if hasPos:
        pos_labels = [item[6] for item in batch]                       # Always position 5 (may be None)
        pos_labels = torch.stack([pl for pl in pos_labels if pl is not None])    # Stack POS labels if they exist (not None)
    else:
        pos_labels = None
    
    if hasAnnotation:
        annotation_labels = [item[7] for item in batch]                # Always position 6 (may be None)
        annotation_labels = torch.stack([al for al in annotation_labels if al is not None])# Stack annotation labels if they exist (not None)
    else:
        annotation_labels = None

    # Build result dictionary
    result = {
        'orig_ids': orig_ids,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': num_labels,
        'raw_texts': raw_texts,
        'raw_labels': raw_labels,
    }
    
    # Add optional components only if they exist
    if pos_labels is not None:
        result['pos_labels'] = pos_labels
    
    if annotation_labels is not None:
        result['annotation_labels'] = annotation_labels
    
    return result

def collate_fn_with_pos(batch):
    """
    Alternative collate function that always expects POS tags
    (Useful when you know POS is enabled)
    """
    orig_ids = np.array([item[0] for item in batch])
    input_ids = torch.stack([item[1][0] for item in batch])
    attention_mask = torch.stack([item[1][1] for item in batch])
    num_labels = torch.stack([item[1][2] for item in batch])
    raw_texts = [item[1][3] for item in batch]
    raw_labels = [item[1][4] for item in batch]
    pos_labels = torch.stack([item[1][5] for item in batch])  # POS labels always present

    return {
        'orig_ids': orig_ids,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': num_labels,
        'raw_texts': raw_texts,
        'raw_labels': raw_labels,
        'pos_labels': pos_labels
    }


def collate_fn_without_pos(batch):
    """
    Alternative collate function for datasets without POS tags
    (Useful when you know POS is disabled)
    """
    orig_ids = np.array([item[0] for item in batch])
    input_ids = torch.stack([item[1][0] for item in batch])
    attention_mask = torch.stack([item[1][1] for item in batch])
    num_labels = torch.stack([item[1][2] for item in batch])
    raw_texts = [item[1][3] for item in batch]
    raw_labels = [item[1][4] for item in batch]

    return {
        'orig_ids': orig_ids,
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': num_labels,
        'raw_texts': raw_texts,
        'raw_labels': raw_labels
    }