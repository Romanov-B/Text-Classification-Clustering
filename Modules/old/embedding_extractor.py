import torch
from transformers import AutoTokenizer, AutoModel
from config import Config

class EmbeddingExtractor:
    """Handles RoBERTa model loading and basic embedding extraction"""
    
    def __init__(self, model_name=Config.MODEL_NAME):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the RoBERTa model and tokenizer"""
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(
            self.model_name, 
            output_hidden_states=True,
            output_attentions=True
        )
        self.model.eval()
    
    def tokenize_texts(self, texts):
        """Tokenize input texts with consistent padding/truncation"""
        return self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=Config.MAX_LENGTH,
            return_attention_mask=True
        )
    
    def get_basic_embeddings(self, texts, pooling_strategy=Config.POOLING_STRATEGY):
        """Extract basic embeddings with specified pooling strategy"""
        inputs = self.tokenize_texts(texts)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        last_hidden_state = outputs.last_hidden_state
        
        if pooling_strategy == "cls":
            embeddings = last_hidden_state[:, 0, :]
        elif pooling_strategy == "mean":
            attention_mask = inputs['attention_mask']
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            embeddings = sum_embeddings / sum_mask
        elif pooling_strategy == "max":
            attention_mask = inputs['attention_mask']
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            last_hidden_state[input_mask_expanded == 0] = -1e9
            embeddings = torch.max(last_hidden_state, 1)[0]
        
        return embeddings.detach().numpy()
    
    def get_all_hidden_states(self, texts):
        """Get all hidden states from the model for layer analysis"""
        inputs = self.tokenize_texts(texts)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        return outputs.hidden_states