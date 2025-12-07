import numpy as np

def preprocess_embeddings(hidden_states, token_strategy='all'):
    """
    Combine specific hidden layers from a batch with flexible token handling

    Args:
        hidden_states_batch: Hidden states from a single batch (list of layer arrays)
        layer_indices: List of layer indices to combine
        combination_method: How to combine layers ('concat', 'sum', 'mean', 'max')
    Returns:
        Combined embeddings for the batch
    """
    processed_embeddings = []

    # Handle tokens based on strategy
    if token_strategy == 'all':
        # For 'all' strategy, we need special handling since layers have shape (batch_size, seq_len, hidden_size)
        # We'll flatten the sequence dimension
        batch_size, seq_len, hidden_size = hidden_states[0].shape
        n_layers = len(hidden_states)

        # Reshape each layer to (batch_size * seq_len, hidden_size)
        flattened_layers = []
        for layer in hidden_states:
            flattened = layer.reshape(batch_size, seq_len*hidden_size)
            flattened_layers.append(flattened)

        processed_embeddings = flattened_layers

    elif token_strategy == 'cls':
        processed_embeddings = [layer[:, 0, :] for layer in hidden_states]
    elif token_strategy == 'mean_pool':
        processed_embeddings = [np.mean(layer, axis=1) for layer in hidden_states]
    elif token_strategy == 'max_pool':
        processed_embeddings = [np.max(layer, axis=1) for layer in hidden_states]
    else:
        raise ValueError(f"Unknown token strategy: {token_strategy}")

    return processed_embeddings

def combine_embeddings(hidden_states, layer_indices, method='concat'):
    """
    Combine embeddings from specified layers using the given method
    Args:
        hidden states: List of hidden layers containing embeddings
        layer indices: List of layer indices to combine
        method: used combination method [concat, sum, mean, max]
    Returns: NumPy array of combined layers
    """
    embeddings = [hidden_states[i] for i in layer_indices]

    if method == 'concat':
        return np.concatenate(embeddings, axis=1)
    elif method == 'sum':
        return np.sum(embeddings, axis=0)
    elif method == 'mean':
        return np.mean(embeddings, axis=0)
    elif method == 'max':
        return np.max(embeddings, axis=0)
    else:
        raise ValueError(f"Unknown combination method: {method}")
    
def reduce_dimensions(reductor, layer_embeddings):
    # Reduce each layer separately
    reduced_embeddings = []
    for embedding in layer_embeddings:
        reduced = reductor.fit_transform(embedding)
        reduced_embeddings.append(reduced)
    return reduced_embeddings