import numpy as np
from sklearn.cluster import KMeans, DBSCAN, HDBSCAN
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy.spatial.distance import cdist
from config import Config

class ClusterAnalyzer:
    """Handles clustering operations and analysis"""
    
    def __init__(self, n_clusters=Config.N_CLUSTERS, method=Config.CLUSTERING_METHOD):
        self.n_clusters = n_clusters
        self.method = method
        self.clusterer = None
        self.clusters = None
    
    def fit_clusters(self, features):
        """Fit clustering algorithm to the features"""
        if self.method == 'kmeans':
            self.clusterer = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        elif self.method == 'dbscan':
            self.clusterer = DBSCAN(eps=0.5, 
                                    min_cluster_size=2,
                                    min_samples=1)
        elif self.method == 'hdbscan':
            self.clusterer = HDBSCAN(min_cluster_size=2,
                                     min_samples = 1,
                                     cluster_selection_epsilon=0.0,
                                     cluster_selection_method='eom')
        else:
            raise ValueError("Unsupported clustering method")
        
        self.clusters = self.clusterer.fit_predict(features)
        return self.clusters
    
    def analyze_cluster_quality(self, features, clusters):
        """Comprehensive analysis of clustering results"""
        metrics = {
            'silhouette': silhouette_score(features, clusters),
            'calinski_harabasz': calinski_harabasz_score(features, clusters),
            'davies_bouldin': davies_bouldin_score(features, clusters)
        }
        
        # Calculate inter-cluster distances
        unique_clusters = np.unique(clusters)
        cluster_centers = []
        
        for cluster_id in unique_clusters:
            cluster_points = features[clusters == cluster_id]
            cluster_centers.append(np.mean(cluster_points, axis=0))
        
        if len(cluster_centers) > 1:
            center_distances = cdist(cluster_centers, cluster_centers)
            metrics['center_distances'] = center_distances
            metrics['min_center_distance'] = np.min(center_distances[center_distances > 0])
            metrics['max_center_distance'] = np.max(center_distances[center_distances > 0])
            metrics['avg_center_distance'] = np.average(center_distances[center_distances > 0])
        
        return metrics
    
    def get_cluster_interpretation(self, metrics):
        """Provide human-readable interpretation of clustering results"""
        silhouette = metrics.get('silhouette', 0)
        
        interpretation = {
            'score': silhouette,
            'quality': '',
            'recommendations': []
        }
        
        if silhouette > 0.7:
            interpretation['quality'] = 'Excellent'
        elif silhouette > 0.5:
            interpretation['quality'] = 'Good'
        elif silhouette > 0.25:
            interpretation['quality'] = 'Fair'
        else:
            interpretation['quality'] = 'Poor'
            interpretation['recommendations'] = [
                'Try different feature extraction methods',
                'Consider supervised learning approach',
                'Add domain-specific preprocessing',
                'Experiment with different clustering algorithms'
            ]
        
        return interpretation