class Config:
    """Central configuration for the requirements analyzer"""
    
    # Model settings
    MODEL_NAME = "roberta-base"
    MAX_LENGTH = 128
    POOLING_STRATEGY = "mean"
    
    # Clustering settings
    N_CLUSTERS = 2
    CLUSTERING_METHOD = "dbscan"
    
    # Visualization settings
    PLOTS_PER_PAGE = 4
    KEY_LAYERS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # Input, early, middle, output
    
    # Analysis settings
    KERNEL_SIZES = [3, 5, 7]  # For convolutional features
    
    @classmethod
    def update(cls, **kwargs):
        """Update configuration dynamically"""
        for key, value in kwargs.items():
            if hasattr(cls, key.upper()):
                setattr(cls, key.upper(), value)