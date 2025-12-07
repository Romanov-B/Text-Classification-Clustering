from scipy.sparse.csgraph import connected_components
import numpy as np

class ClusterSimilarityMatrix:
    def __init__(self):
        self.similarity = None
        self.n_samples = 0
    
    def fit(self, labels):
        """Build similarity matrix from cluster labels"""
        n_samples = len(labels)
        if self.similarity is None:
            self.similarity = np.zeros((n_samples, n_samples))
            self.n_samples = n_samples
        
        # Create binary matrix of same-cluster assignments
        cluster_mask = (labels.reshape(-1, 1) == labels.reshape(1, -1))
        self.similarity += cluster_mask.astype(float)

def ensemble_1(clustering_models, X_vectors, MIN_PROBABILITY):
    clt_sim_matrix = ClusterSimilarityMatrix()
    for model in clustering_models:
        clt_sim_matrix.fit( model.fit_predict(X=X_vectors) ) 

    sim_matrix = clt_sim_matrix.similarity
    norm_sim_matrix = sim_matrix/sim_matrix.diagonal()

    # Transforming the probabilities into graph edges
    # This is very similar to DBSCAN
    graph = (norm_sim_matrix>MIN_PROBABILITY).astype(int)

    # Extractin the connected components
    n_clusters, y_ensemble = connected_components( graph, directed=False, return_labels=True)
    return n_clusters, y_ensemble, norm_sim_matrix, graph

class ConsensusClustering:
    """
    Ensemble clustering that combines multiple base clustering models
    Follows scikit-learn interface with fit(), predict(), and fit_predict() methods
    """
    
    def __init__(self, base_estimators, min_probability=0.6):
        """
        Args:
            base_estimators: List of clustering model instances
            min_probability: Threshold for graph edge creation
        """
        self.base_estimators = base_estimators
        self.min_probability = min_probability
        self.clt_sim_matrix_ = None
        self.norm_sim_matrix_ = None
        self.graph_ = None
        self.labels_ = None
        self.n_clusters_ = None
        
    def fit(self, X, y=None):
        """
        Fit the ensemble clustering model
        
        Args:
            X: array-like of shape (n_samples, n_features)
            y: Ignored (exists for API compatibility)
        
        Returns:
            self: Returns the instance itself
        """
        X = self._validate_data(X)
        
        # Initialize similarity matrix
        self.clt_sim_matrix_ = ClusterSimilarityMatrix()
        
        # Fit all base models and build similarity matrix
        for model in self.base_estimators:
            if hasattr(model, 'fit_predict'):
                labels = model.fit_predict(X)
            else:
                model.fit(X)
                labels = model.predict(X) if hasattr(model, 'predict') else model.labels_
            self.clt_sim_matrix_.fit(labels)
        
        # Build similarity graph
        sim_matrix = self.clt_sim_matrix_.similarity
        diagonal = sim_matrix.diagonal().copy()
        self.norm_sim_matrix_ = sim_matrix / diagonal
        
        # Create graph and find connected components
        self.graph_ = (self.norm_sim_matrix_ > self.min_probability).astype(int)
        self.n_clusters_, self.labels_ = connected_components(
            self.graph_, directed=False, return_labels=True
        )
        
        return self
    
    def predict(self, X):
        """
        Predict cluster labels for new data (not implemented for this ensemble approach)
        
        Note: This ensemble method doesn't support out-of-sample prediction
        since it's based on consensus of multiple clusterings.
        """
        raise NotImplementedError(
            "EnsembleCluster doesn't support out-of-sample prediction. "
            "Use fit_predict() for clustering on the training data."
        )
    
    def fit_predict(self, X, y=None):
        """
        Fit the model and return cluster labels
        
        Args:
            X: array-like of shape (n_samples, n_features)
            y: Ignored (exists for API compatibility)
        
        Returns:
            labels: array of shape (n_samples,) containing cluster labels
        """
        return self.fit(X).labels_
    
    def _validate_data(self, X):
        """Ensure input data is a numpy array"""
        if not isinstance(X, np.ndarray):
            X = np.array(X)
        return X
    
    def get_similarity_matrix(self):
        """Get the normalized similarity matrix"""
        if self.norm_sim_matrix_ is None:
            raise ValueError("Model must be fitted first")
        return self.norm_sim_matrix_
    
    def get_graph(self):
        """Get the similarity graph"""
        if self.graph_ is None:
            raise ValueError("Model must be fitted first")
        return self.graph_
    
class AggregatedClustering:
    """
    Two-stage clustering aggregation: 
    1. Generate multiple base clusterings
    2. Aggregate using a meta-clustering algorithm
    """
    
    def __init__(self, base_estimators, aggregator, similarity_threshold=None):
        """
        Args:
            base_estimators: List of base clustering models
            aggregator: Meta-clustering algorithm for final aggregation
            similarity_threshold: Optional threshold for similarity matrix binarization
        """
        self.base_estimators = base_estimators
        self.aggregator = aggregator
        self.similarity_threshold = similarity_threshold
        self.similarity_matrix_ = None
        self.labels_ = None
        
    def fit(self, X, y=None):
        """Fit the aggregated clustering model"""
        X = self._validate_data(X)
        
        # Stage 1: Build similarity matrix from base clusterings
        similarity_matrix = self._build_similarity_matrix(X)
        self.similarity_matrix_ = similarity_matrix
        
        # Stage 2: Apply aggregator clustering
        if hasattr(self.aggregator, 'fit_predict'):
            # For algorithms with fit_predict
            if self.aggregator.get_params().get('affinity') == 'precomputed':
                self.labels_ = self.aggregator.fit_predict(similarity_matrix)
            else:
                # If aggregator doesn't support precomputed, use the matrix as features
                self.labels_ = self.aggregator.fit_predict(similarity_matrix)
        else:
            # For algorithms that need separate fit and predict
            self.aggregator.fit(similarity_matrix)
            if hasattr(self.aggregator, 'predict'):
                self.labels_ = self.aggregator.predict(similarity_matrix)
            else:
                self.labels_ = self.aggregator.labels_
        
        return self
    
    def _build_similarity_matrix(self, X):
        """Build co-occurrence similarity matrix from base clusterings"""
        clt_sim_matrix = ClusterSimilarityMatrix()
        
        for model in self.base_estimators:
            if hasattr(model, 'fit_predict'):
                labels = model.fit_predict(X)
            else:
                model.fit(X)
                labels = model.predict(X) if hasattr(model, 'predict') else model.labels_
            clt_sim_matrix.fit(labels)
        
        similarity_matrix = clt_sim_matrix.similarity
        
        # Normalize by diagonal (co-occurrence count)
        diagonal = similarity_matrix.diagonal().copy()
        normalized_similarity = similarity_matrix / diagonal
        
        # Apply threshold if specified
        if self.similarity_threshold is not None:
            normalized_similarity = (normalized_similarity > self.similarity_threshold).astype(float)
        
        return normalized_similarity
    
    def predict(self, X):
        """
        Predict cluster labels for new data
        
        Note: This is challenging for aggregation methods since they rely on
        consensus across multiple clusterings of the same data.
        """
        raise NotImplementedError(
            "AggregatedClustering doesn't support out-of-sample prediction. "
            "The method relies on consensus across multiple clusterings of the same dataset."
        )
    
    def fit_predict(self, X, y=None):
        """Fit the model and return cluster labels"""
        return self.fit(X).labels_
    
    def _validate_data(self, X):
        """Ensure input data is a numpy array"""
        if not isinstance(X, np.ndarray):
            X = np.array(X)
        return X
    
    def get_similarity_matrix(self):
        """Get the normalized similarity matrix"""
        if self.similarity_matrix_ is None:
            raise ValueError("Model must be fitted first")
        return self.similarity_matrix_