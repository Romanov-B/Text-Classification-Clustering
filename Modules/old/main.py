import pandas as pd
from embedding_extractor import EmbeddingExtractor
from feature_extractor import FeatureExtractor
from cluster_analyzer import ClusterAnalyzer
from plot_manager import PlotManager
from config import Config

class RequirementsAnalysisApp:
    """Simplified version without method chaining"""
    
    def __init__(self):
        self.extractor = EmbeddingExtractor()
        self.feature_extractor = FeatureExtractor(self.extractor)
        self.cluster_analyzer = ClusterAnalyzer()
        self.visualizationManager = PlotManager()
        self.results = None
        self.metrics = None
        self.interpretation = None
    
    def run_full_analysis(self, requirements):
        """Run the complete analysis pipeline step by step"""
        print("=== STARTING REQUIREMENTS ANALYSIS ===")
        
        # Step 1: Load requirements
        self.requirements = requirements
        print(f"Loaded {len(requirements)} requirements")
        
        # Step 2: Extract features
        print("Extracting multi-layer features...")
        self.features = self.feature_extractor.extract_multi_layer_features(requirements)
        print(f"Feature shape: {self.features.shape}")
        
        # Step 3: Perform clustering
        print("Performing clustering...")
        self.clusters = self.cluster_analyzer.fit_clusters(self.features)
        self.metrics = self.cluster_analyzer.analyze_cluster_quality(self.features, self.clusters)
        
        # Step 4: Generate results
        print("Generating results...")
        self.interpretation = self.cluster_analyzer.get_cluster_interpretation(self.metrics)
        
        self.results = pd.DataFrame({
            'Requirement': requirements,
            'Cluster': self.clusters,
            'Predicted_Type': ['Non-Functional' if c == 0 else 'Functional' for c in self.clusters]
        })
        
        # Step 5: Visualize results
        print("Generating visualizations...")
        layer_embeddings = self.feature_extractor.get_layer_wise_embeddings(requirements)
        self.visualizationManager.create_paginated_plots(layer_embeddings, self.clusters, requirements)
        #self.visualizationManager.plot_metrics_dashboard(self.metrics, self.interpretation)
        
        return self.results, self.metrics, self.interpretation
    
# Example usage
if __name__ == "__main__":
    # Sample requirements
    sample_requirements = [
        "The system shall allow users to create accounts",
        "The application must respond within 2 seconds",
        "User passwords must be encrypted using AES-256",
        "The search functionality shall return results quickly",
        "The interface shall be accessible to disabled users",
        "Users shall be able to reset forgotten passwords",
        "System availability shall be 99.9% during business hours",
        "API responses shall follow RESTful standards",
        "The application shall support multiple languages",
        "User sessions shall expire after 30 minutes of inactivity"
    ]
    
    # Run analysis
    app = RequirementsAnalysisApp()
    results, metrics, interpretation = app.run_full_analysis(sample_requirements)
    
    print("\n=== FINAL RESULTS ===")
    print(results.to_string(index=False))
    print(f"\nSilhouette Score: {metrics['silhouette']:.3f}")
    print(f"\nMinimum cluster distance: {metrics['min_center_distance']:.3f}")
    print(f"\nAverage cluster distance: {metrics['avg_center_distance']:.3f}")
    print(f"\nMaximum cluster distance: {metrics['max_center_distance']:.3f}")
    print(f"Quality Assessment: {interpretation['quality']}")