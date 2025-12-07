import torch
from torch.utils.data import Dataset
from transformers import RobertaTokenizerFast

from collections import Counter
from tqdm import tqdm

class TextDataset(Dataset):
    def __init__(self, data_file, text_name, label_name, label_map, tokenizer=None, 
                 max_length=128, padding_mode = 'max_length', pre_tokenize=True, pos_model=None):
        """
        Custom Dataset for text classification with flexible tokenization strategy.

        Args:
            data_file: Open data file
            text_name: Column name for text data
            label_name: Column name for labels
            label_map: Dictionary mapping label names to numerical values
            tokenizer: Hugging Face tokenizer (default: RoBERTa)
            max_length: Maximum sequence length for tokenization
            pre_tokenize: If True, tokenize all texts during initialization. 
                         If False, tokenize on-the-fly during __getitem__
            pos_model: Model for computing part-of-speech classification on the texts
        """
        self.label_map = label_map
        self.max_length = max_length
        self.padding_mode = padding_mode
        self.pre_tokenize = pre_tokenize
        self.nlp = pos_model
        
        # Basic filtering for anomalies
        data_file = data_file.dropna()
        valid_labels = label_map.keys()
        data_file = data_file[data_file[label_name].isin(valid_labels)]

        # Extract texts and labels
        self.requirements = data_file[text_name].tolist()
        self.labels = data_file[label_name].tolist()
        
        self.numerical_labels = [label_map[label] for label in self.labels]
        self.numerical_labels = torch.tensor(self.numerical_labels)

        # Initialize tokenizer if not provided
        
        if tokenizer is None:
            self.tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base')
        else:
            self.tokenizer = tokenizer
        
        # Set up tokenization strategy based on pre_tokenize parameter
        self._setup_tokenization_strategy()
        
        # POS tagging setup (optional)
        self._setup_pos_tagging()

    def _setup_pos_tagging(self):
        """Setup POS tagging functionality if pos_model is provided"""
        self.include_pos = self.nlp is not None
        
        if self.include_pos:
            # Get POS tags from spaCy model
            self.pos_tag_map = self._create_universal_pos_map()
            print(f"POS tagging enabled with {len(self.pos_tag_map)} tags")
            
            if self.pre_tokenize:
                self._precompute_pos_tags()

    def _create_universal_pos_map(self):
        """Create universal POS tag mapping (simpler than spaCy's detailed tags)"""
        #universal_pos_tags = [
        #    'NOUN', 'VERB', 'ADJ', 'ADV', 'DET', 'ADP', 'CONJ', 
        #    'PRON', 'NUM', 'PART', 'PUNCT', 'X', 'SPACE', 'PAD'
        #]
        pos_tags = self.nlp.get_pipe('tagger').labels
        return {tag: idx for idx, tag in enumerate(pos_tags)}
        
    def _setup_tokenization_strategy(self):
        """Configure the tokenization approach based on pre_tokenize flag."""
        if self.pre_tokenize:
            self._tokenize_all_upfront()
            self._get_item_fn = self._get_pre_tokenized_item
        else:
            self.encodings = None                               # No pre-tokenized data
            self._get_item_fn = self._get_on_demand_item

    def _tokenize_all_upfront(self):
        """Tokenize all texts during initialization (memory-intensive but faster access)."""
        print("Tokenizing all texts upfront...")
        self.encodings = self.tokenizer(
            self.requirements,
            truncation=True,
            padding=self.padding_mode,
            max_length=self.max_length,
            return_tensors='pt'
        )
    
        # Get the actual padded length
        self.actual_max_length = self.encodings['input_ids'].shape[1]
        print(f"Tokenization complete. Actual sequence length: {self.actual_max_length}")
        
        print("Tokenization complete.")

    def _text_to_pos_indices(self, text):
        """Convert text to POS tag indices aligned with RoBERTa tokenization"""
        # Use the SAME tokenization parameters as main tokenization
        encoding = self.tokenizer(
            text, 
            return_offsets_mapping=True, 
            truncation=True, 
            padding="max_length",  # Pad to longest sequence in batch
            max_length=self.actual_max_length,
        )
        
        roberta_tokens = self.tokenizer.convert_ids_to_tokens(encoding['input_ids'])
        offsets = encoding['offset_mapping']
        
        # Get spaCy analysis
        doc = self.nlp(text)
        
        # Create a mapping from character positions to POS tags
        char_to_pos = {}
        for token in doc:
            # Map each character position in this token to its POS tag
            for char_idx in range(token.idx, token.idx + len(token.text)):
                char_to_pos[char_idx] = token.tag_
        
        # Assign POS tags to each RoBERTa token (excluding CLS)
        pos_indices = []
        
        for i, (token, (start, end)) in enumerate(zip(roberta_tokens, offsets)):
            if i == 0:  # Skip [CLS] token
                continue
                
            if start == end:  # Padding or SEP token
                pos_indices.append(self.pos_tag_map.get('PAD', -100))
                continue
            
            # For RoBERTa tokens, find the most common POS in their character span
            pos_counts = {}
            for char_idx in range(start, end):
                if char_idx in char_to_pos:
                    pos_tag = char_to_pos[char_idx]
                    pos_counts[pos_tag] = pos_counts.get(pos_tag, 0) + 1
            
            if pos_counts:
                # Use the most frequent POS tag in this token's character span
                dominant_pos = max(pos_counts.items(), key=lambda x: x[1])[0]
                pos_indices.append(self.pos_tag_map.get(dominant_pos, -404))
            else:
                pos_indices.append(-404)  # Unknown
        
        return torch.tensor(pos_indices)

    def _precompute_pos_tags(self):
        """Pre-compute POS tags for all samples"""
        if not self.include_pos:
            return
            
        print("Pre-computing POS tags...")
        self.pos_labels = []
        
        for text in tqdm(self.requirements, desc="POS Tagging"):
            pos_indices = self._text_to_pos_indices(text)
            self.pos_labels.append(pos_indices)
        
        self.pos_labels = torch.stack(self.pos_labels)
        print("POS tagging complete.")

    def _get_pre_tokenized_item(self, idx):
        """Retrieve pre-tokenized item (fast access)."""
        base_item = (
            self.encodings['input_ids'][idx],
            self.encodings['attention_mask'][idx],
            self.numerical_labels[idx],
            self.requirements[idx],
            self.labels[idx]
        )
        
        # Add POS labels if available
        if self.include_pos and hasattr(self, 'pos_labels'):
            pos_labels = self.pos_labels[idx]
            # Convert tensor to list of indices for mapping
            pos_indices = pos_labels.cpu().tolist()  # Changed to tolist()
            # Map indices to POS tag strings
            pos_texts = [list(self.pos_tag_map.keys())[list(self.pos_tag_map.values()).index(idx)] 
                        if idx in self.pos_tag_map.values() else 'X' 
                        for idx in pos_indices]
                                    
            return base_item + (self.pos_labels[idx],) + (pos_texts,) + (len(pos_texts),)
        elif self.include_pos:
            # Compute POS on-demand even with pre_tokenize
            pos_labels = self._text_to_pos_indices(self.requirements[idx])
            pos_indices = pos_labels.cpu().tolist()  # Changed to tolist()
            pos_texts = [list(self.pos_tag_map.keys())[list(self.pos_tag_map.values()).index(idx)] 
                        if idx in self.pos_tag_map.values() else 'X' 
                        for idx in pos_indices]
            return base_item + (pos_labels,) + (pos_texts,) + (len(pos_texts),)
        else:
            return base_item

    def _get_on_demand_item(self, idx):
        """Tokenize on demand (memory-efficient but slower per access)."""
        encoding = self.tokenizer(
            self.requirements[idx],
            truncation=True,
            padding=self.padding_mode,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        base_item = (
            encoding['input_ids'][0],                   # Remove batch dimension
            encoding['attention_mask'][0],
            self.numerical_labels[idx],
            self.requirements[idx],
            self.labels[idx]
        )
        
        # Add POS labels if available
        if self.include_pos:
            pos_labels = self._text_to_pos_indices(self.requirements[idx])
            return base_item + (pos_labels,)
        else:
            return base_item

    def __len__(self):
        return len(self.requirements)

    def __getitem__(self, idx):
        """
        Return a single item from the dataset using the configured strategy.
        
        Returns:
            Without POS: (input_ids, attention_mask, label, raw_text, text_label)
            With POS: (input_ids, attention_mask, label, raw_text, text_label, pos_labels)
        """
        return self._get_item_fn(idx)
    
    def to(self, device):
        """Move tensors to device (backward compatible)"""
        if hasattr(self, 'encodings'):
            self.encodings = {k: v.to(device) for k, v in self.encodings.items()}
        if hasattr(self, 'numerical_labels'):
            self.numerical_labels = self.numerical_labels.to(device)
        if hasattr(self, 'pos_labels'):
            self.pos_labels = self.pos_labels.to(device)

    def get_class_distribution(self):
        """Return the distribution of classes in the dataset"""
        return Counter(self.labels)

    def get_raw_text(self, idx):
        """Get the raw text and label for a given index"""
        return self.requirements[idx], self.labels[idx]

    def get_pos_tag_map(self):
        """Get the POS tag mapping (returns None if POS not enabled)"""
        return getattr(self, 'pos_tag_map', None)

    def get_memory_info(self):
        """Get information about memory usage of the dataset."""
        text_memory = sum(len(text.encode('utf-8')) for text in self.requirements)
        
        info = {
            'num_samples': len(self.requirements),
            'text_memory_bytes': text_memory,
            'text_memory_mb': text_memory / (1024 * 1024),
            'tokenization_strategy': 'pre-tokenized' if self.pre_tokenize else 'on-demand',
            'pos_tagging_enabled': self.include_pos
        }
        
        if self.pre_tokenize and hasattr(self, 'encodings'):
            token_memory = self.encodings['input_ids'].element_size() * self.encodings['input_ids'].nelement()
            info['token_memory_bytes'] = token_memory
            info['token_memory_mb'] = token_memory / (1024 * 1024)
            info['memory_ratio'] = token_memory / text_memory if text_memory > 0 else 0
            
        if self.include_pos and hasattr(self, 'pos_labels'):
            pos_memory = self.pos_labels.element_size() * self.pos_labels.nelement()
            info['pos_memory_bytes'] = pos_memory
            info['pos_memory_mb'] = pos_memory / (1024 * 1024)
            
        return info
    
    def debug_token_alignment(self, idx=None, text=None, max_display=100):
        """
        Debug the alignment between RoBERTa tokens and POS tags without affecting existing functionality.
        
        Args:
            idx: Dataset index to debug (if None, uses text parameter)
            text: Raw text to debug (if None, uses dataset text at idx)
            max_display: Maximum number of tokens to display
        """
        if text is None:
            if idx is None:
                idx = 0  # Default to first sample
            text = self.requirements[idx]
        
        print("=" * 80)
        print(f"DEBUG TOKEN ALIGNMENT")
        print("=" * 80)
        print(f"Text: {text}")
        print()
        
        # Get RoBERTa tokenization with offsets
        encoding = self.tokenizer(
            text, 
            return_offsets_mapping=True, 
            truncation=True, 
            padding=False,  # No padding for clear visualization
            max_length=self.max_length,
        )
        
        roberta_tokens = self.tokenizer.convert_ids_to_tokens(encoding['input_ids'])
        offsets = encoding['offset_mapping']
        
        # Get spaCy analysis
        doc = self.nlp(text)
        
        # Create a mapping from character positions to POS tags
        char_to_pos = {}
        for token in doc:
            for char_idx in range(token.idx, token.idx + len(token.text)):
                char_to_pos[char_idx] = token.tag_
        
        print(f"{'Position':<8} {'RoBERTa Token':<20} {'Char Span':<12} {'POS Tag':<10} {'Aligned':<8}")
        print("-" * 80)
        
        # Track alignment for each token
        aligned_count = 0
        total_tokens = 0
        
        for i, (token, (start, end)) in enumerate(zip(roberta_tokens, offsets)):
            if i >= max_display:
                break
                
            if i == 0:  # CLS token
                pos_tag = "[CLS]"
                aligned = "N/A"
            elif start == end:  # SEP or special tokens
                pos_tag = "[SEP/PAD]"
                aligned = "N/A"
            else:
                total_tokens += 1
                
                # Find dominant POS in character span
                pos_counts = {}
                for char_idx in range(start, end):
                    if char_idx in char_to_pos:
                        pos_tag = char_to_pos[char_idx]
                        pos_counts[pos_tag] = pos_counts.get(pos_tag, 0) + 1
                
                if pos_counts:
                    dominant_pos = max(pos_counts.items(), key=lambda x: x[1])[0]
                    pos_tag = dominant_pos
                    aligned = "✓"
                    aligned_count += 1
                else:
                    pos_tag = "UNK"
                    aligned = "✗"
            
            char_span = f"{start}-{end}" if start != end else "N/A"
            print(f"{i:<8} {token:<20} {char_span:<12} {pos_tag:<10} {aligned:<8}")
        
        print("-" * 80)
        
        # Show spaCy tokens for comparison
        print("\nspaCy Analysis:")
        print(f"{'Token':<20} {'POS':<10} {'Char Start':<10}")
        print("-" * 50)
        for i, token in enumerate(doc):
            if i >= max_display:
                break
            print(f"{token.text:<20} {token.tag_:<10} {token.idx:<10}")
        
        # Statistics
        if total_tokens > 0:
            alignment_ratio = aligned_count / total_tokens
            print(f"\nAlignment Statistics:")
            print(f"Aligned tokens: {aligned_count}/{total_tokens} ({alignment_ratio:.1%})")
        
        # Show final padded result
        if idx is not None:
            sample = self[idx]
            pos_labels = sample[5]  # POS tags tensor
            pos_texts = sample[6]   # POS tag strings
            
            print(f"\nFinal Padded Result (sample {idx}):")
            print(f"RoBERTa tokens shape: {sample[0].shape}")
            print(f"POS tags shape: {pos_labels.shape}")
            
            # Show non-padded portion
            non_pad_mask = pos_labels != self.pos_tag_map.get('PAD', -100)
            non_pad_indices = non_pad_mask.nonzero(as_tuple=True)[0]
            
            # Replace the problematic section with:
            if len(non_pad_indices) > 0:
                actual_length = len(non_pad_indices)
                print(f"Actual content length: {actual_length} tokens")
                print("\nFirst few aligned tokens (non-padded):")
                
                # Use the tokens we already computed from the unpadded encoding
                for i in range(min(10, actual_length)):
                    if i + 1 < len(roberta_tokens):  # +1 to skip CLS
                        roberta_token = roberta_tokens[i + 1]
                        pos_tag = pos_texts[i] if i < len(pos_texts) else "UNK"
                        print(f"  Position {i + 1}: '{roberta_token}' → {pos_tag}")
        
        print("=" * 80)