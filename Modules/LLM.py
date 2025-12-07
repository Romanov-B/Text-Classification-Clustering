import torch
from tqdm import tqdm
import numpy as np
import gc

def hidden_states_flat(model, dataloader):
    """
    Extract hidden states and return as flat arrays (no batch structure)
    """
    # Store all layers separately
    layer_data = []  # This will be a list of lists: [layer0_all_batches, layer1_all_batches, ...]

    metadata = {
        'orig_ids': [], 'labels': [], 'raw_texts': [], 'raw_labels': []
    }

    model.eval()

    # Initialize layer lists
    num_layers = None

    with tqdm(total = len(dataloader), desc="Extracting hidden states") as pbar:
      # Process each batch
      for batch in dataloader:
            # Access batch components by key (not by tuple unpacking)
            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']
            
            print(input_ids)
            print(attention_mask)

            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                hidden_states = outputs.hidden_states

            # Initialize layer lists on first batch
            if num_layers is None:
                num_layers = len(hidden_states)
                layer_data = [[] for _ in range(num_layers)]

            # Store each layer's data
            for layer_idx, layer_state in enumerate(hidden_states):
                layer_cpu = layer_state.cpu().numpy()
                layer_data[layer_idx].append(layer_cpu)

            # Store metadata
            metadata['orig_ids'].extend(batch['orig_ids'])
            metadata['true_labels'].extend(batch['num_labels'])

            metadata['raw_texts'].extend(batch['raw_texts'])
            metadata['raw_labels'].extend(batch['raw_labels'])

            pbar.update(1)
            gc.collect()

    gc.collect()
    metadata['orig_ids'] = np.array(metadata['orig_ids'])
    metadata['labels'] = torch.stack(metadata['labels'])
    gc.collect()

    print("\nNumber of hidden layers : ",num_layers)

    # Concatenate all batches for each layer
    flat_layers = []
    for layer_idx in range(num_layers):
        flat_layers.append(np.concatenate(layer_data[layer_idx], axis=0))

    return flat_layers, metadata

def hidden_states_pooled(model, dataloader, 
                        layers_to_use='all',        # 'all', 'last_4', 'last_2', or list of indices
                        inter_layer_pool='concat',  # 'mean', 'max', 'concat', 'none'
                        intra_layer_pool='cls',     # 'cls', 'mean', 'max', 'first_last_mean'
                        return_format='numpy',      # 'numpy', 'torch'
                        dtype='float32'):           # 'float32', 'float16'
    """
    Extract and pool hidden states with memory optimization
    
    Args:
        layers_to_use: Which layers to extract
          - 'all': all layers
          - 'last_4': last 4 layers  
          - 'last_2': last 2 layers
          - [0, 2, 4, 6, 8, 10]: specific layer indices
        inter_layer_pool: How to combine across layers
          - 'mean': average across layers
          - 'max': max across layers
          - 'concat': concatenate layers
          - 'none': return all layers separately
        intra_layer_pool: How to combine across sequence tokens
          - 'cls': use only CLS token (position 0)
          - 'mean': average all tokens
          - 'max': max pooling across tokens
          - 'first_last_mean': average of first and last token
        return_format: Output format
          - 'numpy': numpy array
          - 'torch': torch tensor
        dtype: Data type for memory savings
          - 'float32': standard format
          - 'float16': half sized format
    """
    
    all_embeddings = []
    metadata = {
        'orig_ids': [], 'labels': [], 'raw_texts': [], 'raw_labels': []
    }

    model.eval()
    
    #Layers to use
    if isinstance(layers_to_use, str):
        if layers_to_use == 'all':
            layer_indices = None
        elif layers_to_use == 'last_4':
            layer_indices = [-4, -3, -2, -1]
        elif layers_to_use == 'last_2':
            layer_indices = [-2, -1]
        else:
            raise ValueError(f"Unknown layers_to_use: {layers_to_use}")
    else:
        layer_indices = layers_to_use
    
    with tqdm(total=len(dataloader), desc="Extracting hidden states") as pbar:
        for batch in dataloader:
            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']

            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                hidden_states = outputs.hidden_states

            # Determine layer indices on first batch if needed
            if layer_indices is None:
                layer_indices = list(range(len(hidden_states)))
            
            # Select layers to use
            selected_layers = []
            for idx in layer_indices:
                layer = hidden_states[idx]
                selected_layers.append(layer)

            # Apply intra-layer pooling (sequence dimension)
            pooled_sequence = []
            for layer in selected_layers:
                if intra_layer_pool == 'cls':       
                    seq_repr = layer[:, 0, :]       # (batch_size, hidden_dim)
                elif intra_layer_pool == 'mean':
                    seq_repr = layer.mean(dim=1)    # (batch_size, hidden_dim)
                elif intra_layer_pool == 'max':
                    seq_repr = layer.max(dim=1)[0]  # (batch_size, hidden_dim)
                elif intra_layer_pool == 'first_last_mean':
                    first_token = layer[:, 0, :]    # CLS
                    last_token = layer[:, -1, :]    # Last token
                    seq_repr = (first_token + last_token) / 2
                else:
                    raise ValueError(f"Unknown intra_layer_pool: {intra_layer_pool}")
                
                pooled_sequence.append(seq_repr)

            # Apply inter-layer pooling (layer dimension)
            if inter_layer_pool == 'mean':
                layer_repr = torch.stack(pooled_sequence).mean(dim=0)       # (batch_size, hidden_dim)
            elif inter_layer_pool == 'max':
                layer_repr = torch.stack(pooled_sequence).max(dim=0)[0]     # (batch_size, hidden_dim)
            elif inter_layer_pool == 'concat':
                layer_repr = torch.cat(pooled_sequence, dim=1)              # (batch_size, hidden_dim * num_layers)
            elif inter_layer_pool == 'none':
                layer_repr = torch.stack(pooled_sequence)                   # (num_layers, batch_size, hidden_dim)
            else:
                raise ValueError(f"Unknown inter_layer_pool: {inter_layer_pool}")

            # Store metadata
            metadata['orig_ids'].extend(batch['orig_ids'])
            metadata['labels'].extend(batch['labels'])
            metadata['raw_texts'].extend(batch['raw_texts'])
            metadata['raw_labels'].extend(batch['raw_labels'])
            
            #Store embeddings
            all_embeddings.append(layer_repr)
            pbar.update(1)
            
    # Concatenate all batches
    all_embeddings = torch.cat(all_embeddings, axis=1)
    
    # Set dtype
    if dtype == 'float16':
        all_embeddings = all_embeddings.half()
       
    # Go to cpu
    all_embeddings = all_embeddings.cpu()
       
    # Convert to numpy
    if return_format == 'numpy':
        all_embeddings = all_embeddings.numpy()

    # Process metadata
    metadata['orig_ids'] = np.array(metadata['orig_ids'])
    metadata['labels'] = torch.stack(metadata['labels'])

    print(f"\nExtracted {len(all_embeddings[0])} samples")
    print(f"Embedding shape: {all_embeddings.shape}")
    print(f"Layers used: {layer_indices}")
    print(f"Inter-layer pooling: {inter_layer_pool}")
    print(f"Intra-layer pooling: {intra_layer_pool}")
    print(f"Return format: {return_format}")
    print(f"Memory dtype: {dtype}")

    gc.collect()
    
    return all_embeddings, metadata

# Model with classifier layers on top of RoBERTa
class LLMClassifier(torch.nn.Module):
    def __init__(self, LLM, dropout_rate=0.3):
        super(LLMClassifier, self).__init__()
        self.LLM = LLM
        self._dropout_rate = dropout_rate
        
        self.d1 = torch.nn.Dropout(self._dropout_rate)
        self.l1 = torch.nn.Linear(768, 64)
        self.bn1 = torch.nn.LayerNorm(64)
        self.d2 = torch.nn.Dropout(self._dropout_rate)
        self.l2 = torch.nn.Linear(64, 2)

    def forward(self, input_ids, attention_mask):
        # Get the outputs from LLM
        outputs = self.LLM(input_ids=input_ids, attention_mask=attention_mask)
        #last_layer, hidden states = outputs
        last_layer = outputs[0]
        
        #print(outputs[0].shape)
        #print(len(outputs[1]))
        #print(outputs[1][0].shape)

        #print(f"\n\n\n{outputs}")

        # Use the pooler output (CLS token after linear transformation)
        # x = outputs.last_hidden_state[:, 0, :]  # Shape: [batch_size, 768]
        # This is usually the best representation for classification
        x = last_layer
        x = last_layer[:, 0, :]

        LLM_CLS = x

        x = self.d1(x)
        x = self.l1(x)
        x = self.bn1(x)
        x = torch.tanh(x)
        x = self.d2(x)
        x = self.l2(x)

        # Return dictionary for compatibility with MultiTaskLLMClassifier
        return {
            'LLM_Embeddings': LLM_CLS,
            'sentence_logits': x,
            'pos_logits': None,                         # Not available in this model
            'attention_mask': attention_mask[:, 1:]     # For consistency
        }
    
# More memory-efficient version
class BlockLLMClassifier(torch.nn.Module):
    def __init__(self, LLM, dropout_rate=0.3, num_classes = 2):
        super(BlockLLMClassifier, self).__init__()
        self.LLM = LLM
        self._dropout_rate = dropout_rate
        self._num_classes = num_classes
        
        # Sentence classification head
        self.sentence_head = torch.nn.Sequential(
            torch.nn.Dropout(self._dropout_rate),
            torch.nn.Linear(768, 128),
            torch.nn.LayerNorm(128),
            torch.nn.Tanh(),
            torch.nn.Dropout(self._dropout_rate),
            torch.nn.Linear(128, self._num_classes)
        )
        
    def forward(self, input_ids, attention_mask):
        outputs = self.LLM(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state  # [batch_size, seq_len, 768]
        LLM_CLS = last_hidden_state[:, 0, :]
        # Sentence classification from CLS token
        sentence_logits = self.sentence_head(LLM_CLS)
        
        content_attention_mask = attention_mask[:, 1:]  # Remove CLS mask: [batch_size, seq_len-1]
        
        return {
            'LLM_Embeddings': LLM_CLS,
            'sentence_logits': sentence_logits,
            'pos_logits': None,
            'attention_mask': content_attention_mask
        }
   
#Multi head classifier     
class MultiTaskLLMClassifier(torch.nn.Module):
    def __init__(self, LLM, dropout_rate=0.3, num_classes = 2, num_pos_tags=50):
        super(MultiTaskLLMClassifier, self).__init__()
        self.LLM = LLM
        self._dropout_rate = dropout_rate
        self._num_classes = num_classes
        self._num_pos_tags = num_pos_tags
        
        # Sentence classification head
        self.sentence_head = torch.nn.Sequential(
            torch.nn.Dropout(self._dropout_rate),
            torch.nn.Linear(768, 128),
            torch.nn.LayerNorm(128),
            torch.nn.Tanh(),
            torch.nn.Dropout(self._dropout_rate),
            torch.nn.Linear(128, self._num_classes)
        )
        
        # POS tagging head
        self.pos_head = torch.nn.Sequential(
            torch.nn.Dropout(self._dropout_rate),
            torch.nn.Linear(768, 256),
            torch.nn.LayerNorm(256),
            torch.nn.Tanh(),
            torch.nn.Dropout(self._dropout_rate),
            torch.nn.Linear(256, self._num_pos_tags)
        )
        
    def forward(self, input_ids, attention_mask):
        outputs = self.LLM(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state  # [batch_size, seq_len, 768]
        LLM_CLS = last_hidden_state[:, 0, :]
        
        # Sentence classification from CLS token
        sentence_logits = self.sentence_head(LLM_CLS)
        
        content_attention_mask = attention_mask[:, 1:]  # Remove CLS mask: [batch_size, seq_len-1]
        
        # POS tagging from all tokens, excluding cls
        pos_logits = self.pos_head(last_hidden_state[:, 1:, :])  # [batch_size, seq_len-1, num_pos_tags]
        
        return {
            'LLM_Embeddings': LLM_CLS,
            'sentence_logits': sentence_logits,
            'pos_logits': pos_logits,
            'attention_mask': content_attention_mask
        }