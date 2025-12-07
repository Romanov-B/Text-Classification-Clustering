import torch
import torch.nn as nn
import numpy as np
from embedding_extractor import EmbeddingExtractor
from config import Config

class FeatureExtractor:
    """Handles advanced feature engineering and layer processing"""
    
    def __init__(self, extractor):
        self.extractor = extractor
    
    def apply_convolutional_layers(self, embeddings, kernel_sizes=Config.KERNEL_SIZES):
        """Apply convolutional filters to capture n-gram patterns"""
        batch_size, seq_len, hidden_dim = embeddings.shape
        
        # Convert to channel-first format
        embeddings = embeddings.permute(0, 2, 1)
        
        convolutional_features = []
        
        for kernel_size in kernel_sizes:
            conv = nn.Conv1d(
                in_channels=hidden_dim,
                out_channels=128,
                kernel_size=kernel_size,
                padding=kernel_size//2
            )
            
            conv_output = conv(embeddings)
            conv_output = torch.relu(conv_output)
            
            # Global max pooling
            pooled = torch.max(conv_output, dim=2)[0]
            convolutional_features.append(pooled)
        
        return torch.cat(convolutional_features, dim=1)
    
    def extract_multi_layer_features(self, texts, layers=None):
        """Extract and combine features from multiple layers"""
        if layers is None:
            layers = Config.KEY_LAYERS
        
        all_hidden_states = self.extractor.get_all_hidden_states(texts)
        layer_features = []
        
        for layer_idx in layers:
            if layer_idx < len(all_hidden_states):
                embeddings = all_hidden_states[layer_idx]
                conv_features = self.apply_convolutional_layers(embeddings)
                layer_features.append(conv_features)
        
        combined_features = torch.cat(layer_features, dim=1)
        return combined_features.detach().numpy()
    
    def get_layer_wise_embeddings(self, texts, layers=None):
        """Get CLS embeddings from specific layers for analysis"""
        if layers is None:
            layers = Config.KEY_LAYERS
        
        all_hidden_states = self.extractor.get_all_hidden_states(texts)
        layer_embeddings = {}
        
        for layer_idx in layers:
            if layer_idx < len(all_hidden_states):
                cls_embedding = all_hidden_states[layer_idx][:, 0, :].detach().numpy()
                layer_embeddings[f"layer_{layer_idx}"] = cls_embedding
        
        return layer_embeddings