import torch
from torch.utils.data import Dataset
from transformers import RobertaTokenizerFast

from collections import Counter
from tqdm import tqdm

class TextDataset(Dataset):
    def __init__(self, data_file, text_name, label_name, label_map, tokenizer=None, 
                 max_length=128, padding_mode = 'max_length', pre_tokenize=True, pos_model=None,
                 combine_pos_with_input=False, labeller = None, annotation_shift_map=None, ):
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
            combine_pos_with_input: If True, combines POS tags with input_ids into a single vector
            pos_vocab_size: Vocabulary size for POS tags (if None, auto-detected)
            labeller: A model for generating additional labels for model training or recognition tasks
        """
        self.label_map = label_map
        self.max_length = max_length
        self.padding_mode = padding_mode
        self.pre_tokenize = pre_tokenize
        self.nlp = pos_model
        self.labeller = labeller
        self.labeller_labels = None
        self.annotation_shift_map = annotation_shift_map if annotation_shift_map else {}
        
        valid_labels = self.label_map.keys()
        self.reverse_map = {}
        for string, number in self.label_map.items():
            self.reverse_map.setdefault(number, []).append(string)
        
        # NEW: Configuration for combining POS with input
        self.combine_pos_with_input = combine_pos_with_input
        
        # Basic filtering for anomalies
        data_file = data_file.dropna()
        data_file = data_file[data_file[label_name].isin(valid_labels)]

        # Extract texts and labels
        self.requirements = data_file[text_name].tolist()
        self.labels = data_file[label_name].tolist()
        
        self.numerical_labels = [self.label_map[label] for label in self.labels]
        self.numerical_labels = torch.tensor(self.numerical_labels)

        # Initialize tokenizer if not provided
        if tokenizer is None:
            self.tokenizer = RobertaTokenizerFast.from_pretrained('roberta-base')
        else:
            self.tokenizer = tokenizer
        
        # Setup labeller
        self._setup_labeller()
        
        # POS tagging setup (optional)
        self._setup_pos_tagging()
        
        # Set up tokenization strategy based on pre_tokenize parameter
        self._setup_tokenization_strategy()
        
        # NEW: Setup for combined POS + input vectors
        self._setup_combined_vectors()

    def _setup_labeller(self):
        """Setup annotation labeller for generating sequence labels"""
        if self.labeller is not None:
            print("Annotation labeller enabled")
            # Precompute annotations for all texts if pre_tokenize is True
            if self.pre_tokenize:
                self._precompute_annotations()
            else:
                self.labeller_labels = None  # Compute on-demand

    def _precompute_annotations(self):
        """Precompute annotation labels for all samples"""
        if self.labeller is None:
            return
            
        print("Pre-computing annotation labels...")
        self.labeller_labels = []
        
        for i, text in enumerate(tqdm(self.requirements, desc="Annotation Labelling")):
            annotations = self.labeller.forward(text)
            numerical_label = self.numerical_labels[i].item()  # Get numerical label
            # Apply universal shift mapping
            mapped_annotations = self._apply_nfr_mapping(annotations, numerical_label)
            padded_annotations = self._pad_annotations(mapped_annotations)
            self.labeller_labels.append(padded_annotations)
        
        self.labeller_labels = torch.stack(self.labeller_labels)
        print("Annotation labelling complete.")

    def _pad_annotations(self, annotations, target_length=None):
        """Pad annotation sequences to match tokenized sequence length"""
        if target_length is None:
            target_length = self.actual_max_length if hasattr(self, 'actual_max_length') else self.max_length
        
        if len(annotations) >= target_length:
            return torch.tensor(annotations[:target_length])
        else:
            # Pad with zeros (O tag)
            padded = annotations + [-100] * (target_length - len(annotations))
            return torch.tensor(padded)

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
        pos_tags = self.nlp.get_pipe('tagger').labels
        return {tag: idx for idx, tag in enumerate(pos_tags)}
    
    def _setup_tokenization_strategy(self):
        """Configure the tokenization approach based on pre_tokenize flag."""
        if self.pre_tokenize:
            print("pre tokenizing all items")
            self._tokenize_all_upfront()
            self._get_item_fn = self._get_pre_tokenized_item
        else:
            print("setup tokenization on-demand")
            self.encodings = None                               # No pre-tokenized data
            self._get_item_fn = self._get_on_demand_item
    
    # NEW: Setup for combined vectors
    def _setup_combined_vectors(self):
        """Setup for combining POS tags with input tokens into single vectors"""
        if self.combine_pos_with_input and self.include_pos:
            print("Combining POS tags with input tokens into single vectors")
            
            # Calculate combined vocabulary size
            self.llm_vocab_size = self.tokenizer.vocab_size
            self.pos_vocab_size = self.nlp.vocab.length
            
            # Create offset for POS tags in the combined vocabulary
            self.pos_offset = self.llm_vocab_size + 100
            
            # Combined vocabulary size
            self.combined_vocab_size = self.llm_vocab_size + self.pos_vocab_size
            
            print(f"LLM vocab size: {self.llm_vocab_size}")
            print(f"POS vocab size: {self.pos_vocab_size}")
            print(f"Combined vocab size: {self.combined_vocab_size}")
            
            if self.pre_tokenize and hasattr(self, 'encodings') and hasattr(self, 'pos_labels'):
                self._precompute_combined_vectors()

    # NEW: Precompute combined vectors
    def _precompute_combined_vectors(self):
        """Precompute combined input_ids + POS vectors"""
        print("Precomputing combined input + POS vectors...")
        
        self.combined_input_ids = []
        self.combined_attention_masks = []  # NEW: Need extended attention masks
        
        for i in tqdm(range(len(self.requirements)), desc="Combining vectors"):
            input_ids = self.encodings['input_ids'][i]
            attention_mask = self.encodings['attention_mask'][i]
            pos_labels = self.pos_labels[i] if hasattr(self, 'pos_labels') else self._text_to_pos_indices(self.requirements[i])
            #pos_attention = torch.ones_like(pos_labels)  
            pos_attention = (pos_labels != self.pos_tag_map.get('PAD', -100)).long()
            
            combined_attention = torch.cat((attention_mask, pos_attention))
            combined_vector = self._create_combined_vector(input_ids, pos_labels)
            
            self.combined_attention_masks.append(combined_attention)
            self.combined_input_ids.append(combined_vector)
        
        self.combined_input_ids = torch.stack(self.combined_input_ids)
        self.combined_attention_masks = torch.stack(self.combined_attention_masks)
        print("Combined vectors computation complete.")

    # NEW: Create combined vector from input_ids and POS tags
    def _create_combined_vector(self, input_ids, pos_labels):
        """
        Combine input_ids and POS tags into a single vector.
        
        Strategy: 
        - Regular tokens remain as their original input_ids (0 to llm_vocab_size-1)
        - POS tags are mapped to llm_vocab_size + pos_tag_id
        - We create a new vector where each position contains either:
          * Original token ID (for non-special tokens)
          * POS-enhanced token ID (for tokens we want to augment with POS)
        """
        combined_vector = []
        
        # Combine: use POS offset + POS tag ID
        pos_vector = self.pos_offset + pos_labels
        combined_vector = torch.cat((input_ids, pos_vector))
        
        return combined_vector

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

    def _text_to_pos_indices(self, text):
        """Convert text to POS tag indices aligned with RoBERTa tokenization"""
        # Use the SAME tokenization parameters as main tokenization
        encoding = self.tokenizer(
            text, 
            return_offsets_mapping=True, 
            truncation=True, 
            padding="max_length",  # Pad to longest sequence in batch
            max_length=self.actual_max_length if hasattr(self, 'actual_max_length') else self.max_length,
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
        """Retrieve pre-tokenized item with rigid output structure"""
        # Get base components
        if self.combine_pos_with_input and self.include_pos and hasattr(self, 'combined_input_ids'):
            input_ids = self.combined_input_ids[idx]
            attention_mask = self.combined_attention_masks[idx]
        else:
            input_ids = self.encodings['input_ids'][idx]
            attention_mask = self.encodings['attention_mask'][idx]
        
        # Always return same structure: (input_ids, attention_mask, numerical_label, raw_text, text_label, pos_labels, annotation_labels)
        pos_labels = None
        annotation_labels = None
        
        # Get POS labels if available
        if self.include_pos and hasattr(self, 'pos_labels') and not self.combine_pos_with_input:
            pos_labels = self.pos_labels[idx]
        elif self.include_pos and not self.combine_pos_with_input:
            pos_labels = self._text_to_pos_indices(self.requirements[idx])
        
        # Get annotation labels if available
        if self.labeller is not None and hasattr(self, 'labeller_labels'):
            annotation_labels = self.labeller_labels[idx]
        
        return (
            idx,
            input_ids,
            attention_mask,
            self.numerical_labels[idx],
            self.requirements[idx],
            self.labels[idx],
            pos_labels,           # Always position 5 - None if not available
            annotation_labels     # Always position 6 - None if not available
        )

    def _get_on_demand_item(self, idx):
        """Tokenize on demand with rigid output structure"""
        encoding = self.tokenizer(
            self.requirements[idx],
            truncation=True,
            padding=self.padding_mode,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Get base components
        if self.combine_pos_with_input and self.include_pos:
            pos_labels = self._text_to_pos_indices(self.requirements[idx])
            input_ids = self._create_combined_vector(encoding['input_ids'][0], pos_labels)
        else:
            input_ids = encoding['input_ids'][0]
        
        attention_mask = encoding['attention_mask'][0]
        
        # Initialize optional components
        pos_labels_out = None
        annotation_labels = None
        
        # Get POS labels if available and not combined
        if self.include_pos and not self.combine_pos_with_input:
            pos_labels_out = self._text_to_pos_indices(self.requirements[idx])
        
        # Get annotation labels if available
        if self.labeller is not None:
            annotations = self.labeller.forward(self.requirements[idx])
            numerical_label = self.numerical_labels[idx].item()
            mapped_annotations = self._apply_nfr_mapping(annotations, numerical_label)
            annotation_labels = self._pad_annotations(mapped_annotations, target_length=len(input_ids))
        
        return (
            idx,
            input_ids,
            attention_mask,
            self.numerical_labels[idx],
            self.requirements[idx],
            self.labels[idx],
            pos_labels_out,       # Always position 5 - None if not available
            annotation_labels     # Always position 6 - None if not available
        )
    
    def __len__(self):
        return len(self.requirements)

    def __getitem__(self, idx):
        """
        Return a single item from the dataset using the configured strategy.
        
        Returns:
            Without POS: (input_ids, attention_mask, label, raw_text, text_label)
            With POS (not combined): (input_ids, attention_mask, label, raw_text, text_label, pos_labels)
            With POS (combined): (combined_input_ids, attention_mask, label, raw_text, text_label)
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
        # NEW: Move combined vectors if they exist
        if hasattr(self, 'combined_input_ids'):
            self.combined_input_ids = self.combined_input_ids.to(device)
        if hasattr(self, 'combined_attention_masks'):  # ADD THIS
            self.combined_attention_masks = self.combined_attention_masks.to(device)

    def get_class_distribution(self):
        """Return the distribution of classes in the dataset"""
        return Counter(self.labels)

    def get_raw_text(self, idx):
        """Get the raw text and label for a given index"""
        return self.requirements[idx], self.labels[idx]

    def get_pos_tag_map(self):
        """Get the POS tag mapping (returns None if POS not enabled)"""
        return getattr(self, 'pos_tag_map', None)
    
    # NEW: Get combined vocabulary info
    def get_combined_vocab_info(self):
        """Get information about combined vocabulary"""
        if not self.combine_pos_with_input:
            return None
        
        return {
            'llm_vocab_size': self.llm_vocab_size,
            'pos_vocab_size': self.pos_vocab_size,
            'combined_vocab_size': self.combined_vocab_size,
            'pos_offset': self.pos_offset
        }

    def get_memory_info(self):
        """Get information about memory usage of the dataset."""
        text_memory = sum(len(text.encode('utf-8')) for text in self.requirements)
        
        info = {
            'num_samples': len(self.requirements),
            'text_memory_bytes': text_memory,
            'text_memory_mb': text_memory / (1024 * 1024),
            'tokenization_strategy': 'pre-tokenized' if self.pre_tokenize else 'on-demand',
            'pos_tagging_enabled': self.include_pos,
            'combined_vectors': self.combine_pos_with_input  # NEW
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
            
        # NEW: Memory info for combined vectors
        if self.combine_pos_with_input and hasattr(self, 'combined_input_ids'):
            combined_memory = self.combined_input_ids.element_size() * self.combined_input_ids.nelement()
            info['combined_memory_bytes'] = combined_memory
            info['combined_memory_mb'] = combined_memory / (1024 * 1024)
            
        return info
    
    def _apply_nfr_mapping(self, annotations, numerical_label):
        """Apply universal annotation shift mapping based on numerical label"""
        if not self.annotation_shift_map or numerical_label not in self.annotation_shift_map:
            return annotations
        
        shift_rules = self.annotation_shift_map[numerical_label]
        # Apply mapping: shift old annotations to new values
        return [shift_rules.get(label, label) for label in annotations]
    
    def get_annotation_info(self):
        """Get information about annotation labelling with universal shift mapping"""
        if self.labeller is None:
            return None
        
        return {
            'annotation_categories': self.labeller.category_map,
            'num_annotation_classes': len(set(self.labeller.category_map.values())) + 1,
            'precomputed': hasattr(self, 'labeller_labels'),
            'annotation_shift_map': self.annotation_shift_map,
            'shift_applied_to_labels': list(self.annotation_shift_map.keys())
        }
    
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
        
        # NEW: Show combined token info if enabled
        if self.combine_pos_with_input and self.include_pos:
            print(f"{'Position':<8} {'RoBERTa Token':<20} {'Char Span':<12} {'POS Tag':<10} {'Combined ID':<12} {'Aligned':<8}")
            print("-" * 90)
        else:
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
                combined_id = "N/A"
            elif start == end:  # SEP or special tokens
                pos_tag = "[SEP/PAD]"
                aligned = "N/A"
                combined_id = "N/A"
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
                    
                    # NEW: Calculate combined ID
                    if self.combine_pos_with_input and self.include_pos:
                        pos_id = self.pos_tag_map.get(dominant_pos, -404)
                        if pos_id >= 0:
                            combined_id = self.pos_offset + pos_id
                        else:
                            combined_id = "INV"
                else:
                    pos_tag = "UNK"
                    aligned = "✗"
                    combined_id = "INV"
            
            char_span = f"{start}-{end}" if start != end else "N/A"
            
            # NEW: Print with combined ID if enabled
            if self.combine_pos_with_input and self.include_pos:
                print(f"{i:<8} {token:<20} {char_span:<12} {pos_tag:<10} {combined_id:<12} {aligned:<8}")
            else:
                print(f"{i:<8} {token:<20} {char_span:<12} {pos_tag:<10} {aligned:<8}")
        
        print("-" * (90 if self.combine_pos_with_input and self.include_pos else 80))
        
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
            
            # NEW: Handle different return formats based on configuration
            if self.combine_pos_with_input and self.include_pos:
                input_ids = sample[0]
                print(f"\nFinal Combined Result (sample {idx}):")
                print(f"Combined input_ids shape: {input_ids.shape}")
                print(f"Unique values in combined: {torch.unique(input_ids)}")
            else:
                input_ids = sample[0]
                if self.include_pos and len(sample) > 5:
                    pos_labels = sample[5]
                    print(f"\nFinal Padded Result (sample {idx}):")
                    print(f"RoBERTa tokens shape: {input_ids.shape}")
                    print(f"POS tags shape: {pos_labels.shape}")
        
        print("=" * 80)