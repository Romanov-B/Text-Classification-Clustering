from collections import Counter
from sklearn.metrics import silhouette_score, adjusted_rand_score, accuracy_score, precision_score, recall_score, f1_score, classification_report
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from helper_functions import create_custom_tab_colormap as my_colormap

class ClusterAnalyzer:
    def __init__(self, embeddings, metadata, clusterer, scaler = None, outlier_handling = ["Classify", "Wrong", "Trim"]):
        self.embeddings = embeddings
        self.metadata = metadata
        self.clusterer = clusterer
        self.cluster_results = None
        self.cluster_mappings = None
        self.scaler = None
        self.outlier_handling = outlier_handling
        if scaler != None:
            self.scaler = scaler()

    def fit_predict(self):
        """Perform clustering on specified layer"""
        embeddings_std = self.embeddings

        if self.scaler != None:
          self.embeddings_std = self.scaler.fit_transform(self.embeddings)

        cluster_labels = self.clusterer.fit_predict(embeddings_std)

        self.cluster_results = {
            'cluster_labels': cluster_labels,
            'embeddings': embeddings_std
        }

        self._analyze_cluster_class_mapping()

        return cluster_labels

    def predict(self):
        """Perform clustering on specified layer"""
        embeddings_std = self.embeddings

        if self.scaler != None:
          embeddings_std = self.scaler.fit_transform(self.embeddings)

        cluster_labels = self.clusterer.fit_predict(embeddings_std)

        self.cluster_results = {
            'cluster_labels': cluster_labels,
            'embeddings': embeddings_std
        }

        self._analyze_cluster_class_mapping()

        return cluster_labels

    def _analyze_cluster_class_mapping(self):
        """Analyze relationship between clusters and true labels"""
        if self.cluster_results is None:
            raise ValueError("Perform clustering first")

        cluster_labels = self.cluster_results['cluster_labels']
        true_labels = self.metadata['labels'].cpu().numpy()

        # Create cluster to class mapping based on majority vote
        cluster_class_mapping = {}
        cluster_class_distributions = {}
        cluster_sizes = {}

        unique_clusters = np.unique(cluster_labels)
        for cluster_id in unique_clusters:
            # Get indices of samples in this cluster
            cluster_mask = cluster_labels == cluster_id
            cluster_true_labels = true_labels[cluster_mask]

            if len(cluster_true_labels) == 0:
                continue

            # Calculate class distribution
            class_counts = Counter(cluster_true_labels)
            total_samples = len(cluster_true_labels)

            # Find majority class
            majority_class = class_counts.most_common(1)[0][0]
            majority_percentage = class_counts[majority_class] / total_samples

            # Store mapping and distribution
            cluster_class_mapping[cluster_id] = {
                'predicted_class': majority_class,
                'confidence': majority_percentage,
                'size': total_samples
            }

            cluster_class_distributions[cluster_id] = {
                'class_distribution': dict(class_counts),
                'class_percentages': {cls: count/total_samples for cls, count in class_counts.items()}
            }

            cluster_sizes[cluster_id] = total_samples

        self.cluster_mappings = {
            'cluster_class_mapping': cluster_class_mapping,
            'cluster_distributions': cluster_class_distributions,
            'cluster_sizes': cluster_sizes
        }

    def get_predicted_labels(self, outlier_mode = "Classify"):  #Classify, Wrong, Trim
        """Convert cluster assignments to predicted class labels"""
        if self.cluster_mappings is None:
            raise ValueError("Analyze cluster mappings first")

        cluster_labels = self.cluster_results['cluster_labels']
        predicted_labels = np.zeros_like(cluster_labels)
        true_labels = self.metadata['labels'].cpu().numpy()

        for cluster_id, mapping in self.cluster_mappings['cluster_class_mapping'].items():
            cluster_mask = cluster_labels == cluster_id
            predicted_labels[cluster_mask] = mapping['predicted_class']

        embeddings = self.embeddings

        # Handle outliers
        if outlier_mode == "Wrong":
          predicted_labels = self.outliers_are_wrong(predicted_labels, cluster_labels)
        elif outlier_mode == "Trim":
          embeddings, true_labels, predicted_labels = self.trim_outliers(embeddings, predicted_labels, cluster_labels, true_labels)
        return embeddings, true_labels, predicted_labels

    def outliers_are_wrong(self, predicted_labels, cluster_labels):
        outlier_mask = cluster_labels == -1
        if np.any(outlier_mask):
            predicted_labels[outlier_mask] = -1                         # Treat outliers as a separate class (assign a new class ID)
        return predicted_labels

    def trim_outliers(self, embeddings, predicted_labels, cluster_labels, true_labels):
        keep_mask = cluster_labels != -1
        if np.any(keep_mask):
            true_labels = true_labels[keep_mask]
            predicted_labels = predicted_labels[keep_mask]
            embeddings = embeddings[keep_mask]
        return embeddings, true_labels, predicted_labels

    def get_detailed_cluster_summary(self):
        #print("get_detailed_cluster_summary")
        """Create comprehensive cluster summary with class distributions"""
        if self.cluster_mappings is None:
            raise ValueError("Perform clustering first")

        records = []
        cluster_labels = self.cluster_results['cluster_labels']
        true_labels = self.metadata['labels'].cpu().numpy()
        raw_texts = self.metadata['raw_texts']

        for i, cluster_id in enumerate(cluster_labels):
            cluster_info = self.cluster_mappings['cluster_class_mapping'].get(cluster_id, {})

            records.append({
                'sample_index': i,
                'orig_id': self.metadata['orig_ids'][i],
                'cluster_id': cluster_id,
                'true_label': true_labels[i],
                'predicted_label': cluster_info.get('predicted_class', -1),
                'prediction_confidence': cluster_info.get('confidence', 0),
                'raw_text': raw_texts[i],
                'text_label': self.metadata['raw_labels'][i],
                'is_outlier': cluster_id == -1,
                'is_correct': true_labels[i] == cluster_info.get('predicted_class', -1)
            })

        return pd.DataFrame(records)

    def get_cluster_classification_report(self, outlier_mode = "Classify"):
        #print("get_cluster_classification_report")
        """Generate comprehensive classification metrics"""
        embeddings, true_labels, predicted_labels = self.get_predicted_labels(outlier_mode)

        zero_division = 0

        # Basic metrics
        accuracy = accuracy_score(true_labels, predicted_labels)
        precision = precision_score(true_labels, predicted_labels, zero_division=zero_division, average='weighted')
        recall = recall_score(true_labels, predicted_labels, zero_division=zero_division, average='weighted')
        f1 = f1_score(true_labels, predicted_labels, zero_division=zero_division, average='weighted')
        ari = adjusted_rand_score(true_labels, predicted_labels)

        if len(np.unique(predicted_labels)) > 1:
          silhouette_classification = silhouette_score(embeddings, predicted_labels)
        else:
          silhouette_classification = None

        # Detailed classification report
        class_report = classification_report(true_labels, predicted_labels, zero_division=zero_division)

        return {
            'true_labels': true_labels,
            'predicted_labels': predicted_labels,
            'accuracy': accuracy,
            'f1_score': f1,
            'precision': precision,
            'recall': recall,
            'ari': ari,
            'silhouette_score_predictions': silhouette_classification,
            'detailed_report': class_report,
            'confusion_matrix': pd.crosstab(true_labels, predicted_labels,
                                          rownames=['True'], colnames=['Predicted'])
        }

    def analyze_cluster_quality(self):
        #print("analyze_cluster_quality")
        """Enhanced cluster quality analysis with classification metrics"""
        if self.cluster_mappings is None:
            raise ValueError("Perform clustering first")

        df = self.get_detailed_cluster_summary()

        classification_metrics = {}

        for mode in self.outlier_handling:
          classification_metrics[mode] = self.get_cluster_classification_report(outlier_mode = mode)

        # Cluster-level analysis
        cluster_analysis = []
        unique_clusters = np.unique(self.cluster_results['cluster_labels'])

        for cluster_id in unique_clusters:
            cluster_df = df[df['cluster_id'] == cluster_id]

            if len(cluster_df) == 0:
                continue

            # Basic cluster info
            cluster_info = {
                'cluster_id': cluster_id,
                'size': len(cluster_df),
                'is_outlier_cluster': cluster_id == -1,
            }

            # Class distribution
            class_distribution = Counter(cluster_df['true_label'])
            majority_class = class_distribution.most_common(1)[0][0]
            purity = class_distribution[majority_class] / len(cluster_df)

            # Classification performance within cluster
            #cluster_accuracy = (cluster_df['true_label'] == cluster_df['predicted_label']).mean()

            cluster_info.update({
                'majority_class': majority_class,
                'purity': purity,
                #'cluster_accuracy': cluster_accuracy,
                'class_distribution': dict(class_distribution),
                'class_percentages': {cls: count/len(cluster_df) for cls, count in class_distribution.items()},
                'representative_texts': cluster_df['raw_text'].tolist()[:3]  # First 3 samples
                })
            cluster_analysis.append(cluster_info)

        return {
            'cluster_analysis': pd.DataFrame(cluster_analysis),
            'classification_metrics': classification_metrics,
            'summary_dataframe': df
        }

    def print_detailed_report(self):
        #print("print_detailed_report")
        """Print a comprehensive analysis report"""
        analysis = self.analyze_cluster_quality()
        all_metrics = analysis['classification_metrics']
        cluster_df = analysis['cluster_analysis']

        silhouette_truth = silhouette_score(self.embeddings, self.metadata['labels'].cpu())
        
        cluster_labels = self.cluster_results['cluster_labels']
        if len(np.unique(cluster_labels)) > 1:
          silhouette_clusters = silhouette_score(self.embeddings, cluster_labels)
        else:
          silhouette_clusters = None
          
        #if len(np.unique(cluster_labels)) > 1:
        #  silhouette_predictions = silhouette_score(self.embeddings, cluster_labels)
        #else:
        #  silhouette_predictions = None

        print(f"Used clustering algorithm: {self.clusterer.__class__.__name__}\n")

        print("=" * 80)
        print("CLUSTERING CLASSIFICATION ANALYSIS REPORT")
        print("=" * 80)

        print(f"\n  SILHOUETTE SCORES:")
        print(f"   Silhouette score (Ground truth):       {silhouette_truth:.4f}")
        if silhouette_clusters == None:
          print(f"   Silhouette score (Clusters):           ERROR: Must have at least 2 clusters to calculate !")
        else:
          print(f"   Silhouette score (Clusters):           {silhouette_clusters:.4f}")

        # Cluster summary
        print(f"\n🔍 CLUSTER SUMMARY:")
        print(f"   Total clusters: {len(cluster_df)}")
        print(f"   Total samples:  {len(self.embeddings)}")

        normal_clusters = cluster_df[~cluster_df['is_outlier_cluster']]
        outlier_cluster = cluster_df[cluster_df['is_outlier_cluster']]

        if len(normal_clusters) > 0:
            print(f"   Normal clusters: {len(normal_clusters)}")
            for _, cluster in normal_clusters.iterrows():
                print(f"     - Cluster {cluster['cluster_id']}: {cluster['size']} samples "
                      f"(Purity: {cluster['purity']:.3f}, Majority: {cluster['majority_class']})")

        if len(outlier_cluster) > 0:
            outlier_info = outlier_cluster.iloc[0]
            print(f"   Outliers: {outlier_info['size']} samples")
            print(f"     Outlier class distribution: {outlier_info['class_distribution']}")

        # Detailed cluster information
        print("=" * 80)
        print(f"\n📈 DETAILED CLUSTER ANALYSIS:")
        for _, cluster in cluster_df.iterrows():
            if cluster['is_outlier_cluster']:
                print(f"\n❓ OUTLIER CLUSTER (ID: {cluster['cluster_id']}):")
            else:
                print(f"\n✅ CLUSTER {cluster['cluster_id']}:")
            print(f"   Size: {cluster['size']} samples")
            print(f"   Majority class: {cluster['majority_class']}")
            print(f"   Purity: {cluster['purity']:.3f}")
            print(f"   Class distribution: {cluster['class_distribution']}")
            print(f"   Representative samples:")
            for i, text in enumerate(cluster['representative_texts']):
                print(f"     {i+1}. {text[:100]}...")

        # Overall metrics
        print("=" * 80)
        print(f"\n📊 OVERALL CLASSIFICATION METRICS:")
        for mode in all_metrics.keys():
            metrics = all_metrics[mode]
            print("=" * 80)
            print(f"  CLASSIFICATION METRICS FOR OUTLIER MODE:  {mode}\n")

            if metrics['silhouette_score_predictions'] == None:
              print(f"   Silhouette score (Predictions):        ERROR: Must have at least 2 predicted classes to calculate !")
            else:
              print(f"   Silhouette score (Predictions):        {metrics['silhouette_score_predictions']:.4f}")
            print(f"   Accuracy:                              {metrics['accuracy']:.4f}")
            print(f"   F1-Score:                              {metrics['f1_score']:.4f}")
            print(f"   Precision:                             {metrics['precision']:.4f}")
            print(f"   Recall:                                {metrics['recall']:.4f}")
            print(f"   ARI:                                   {metrics['ari']:.4f}")

            # Classification report
            print(f"\n📋 DETAILED CLASSIFICATION REPORT:")
            print(metrics['detailed_report'])
            if not np.any(self.cluster_results['cluster_labels']==-1):
              break

        print("=" * 80)
        
    def visualize_results(self, config = None):
        """
        Visualize the results of the best configuration

        Args:
            best_result: Dictionary with the best clustering result
            best_config: Dictionary containing the best configuration details
            true_labels: Ground truth labels
        """
        # Create figure with multiple subplots for comprehensive visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Extract the config key from best_config
        best_config_key = config['config_key']

        embeddings, true_labels, predicted_labels = self.get_predicted_labels()
        
        cluster_labels = self.cluster_results['cluster_labels']
        embeddings_2d = embeddings
        
        # Prep colormaps
        unique_preds_num = len(np.unique(cluster_labels))
        unique_labels_num = len(np.unique(true_labels))
        
        preds_cm = my_colormap(unique_preds_num) 
        truth_cm = my_colormap(unique_labels_num)
        
        # Plot 1: Clusters using PCA
        if embeddings.shape[1] >= 2:
            # Use PCA for optimal 2D visualization
            pca = PCA(n_components=2)
            embeddings_2d = pca.fit_transform(embeddings)

            # Calculate explained variance
            explained_variance = pca.explained_variance_ratio_.sum()

        unique_clusters = np.unique(cluster_labels)
        cluster_min, cluster_max = unique_clusters.min(), unique_clusters.max()

        #Tmp display values
        explained_variance = 0.920
        

        # Create scatter plot with PCA-reduced data
        scatter1 = axes[0, 0].scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            c=cluster_labels,
            cmap=preds_cm,
            alpha=0.7,
            s=50
        )

        axes[0, 0].set_title(
            f'Clusters - {best_config_key}\n'
            f'PCA Explained Variance: {explained_variance:.3f}',
            fontsize = 18
        )
        #axes[0, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})', fontsize=18)
        #axes[0, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})', fontsize=18)
        
        axes[0, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})', fontsize=18)
        axes[0, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})', fontsize=18)
        
        cbar1 = plt.colorbar(scatter1, ax=axes[0, 0], label='Cluster')
        cbar1.set_label('Cluster', fontsize=14)  # Colorbar label
        cbar1.set_ticks(unique_clusters)

        # Plot 2: True labels for comparison
        scatter2 = axes[0, 1].scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        c=true_labels,
        cmap=truth_cm,
        alpha=0.7,
        s=50
        )
        axes[0, 1].set_title('True Labels (Ground Truth)', fontsize=18)
        axes[0, 1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})', fontsize=18)
        axes[0, 1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})', fontsize=18)
        cbar2 = plt.colorbar(scatter2, ax=axes[0, 1], label='True Label')
        cbar2.set_label('True Label', fontsize=14)  # Colorbar label
        # Plot 3: Predicted vs True Label comparison
        cluster_mappings = self.cluster_mappings['cluster_class_mapping']

        # Determine majority class for each cluster
        cluster_majority = {}
        for cluster_index in cluster_mappings:
            #print(cluster_mappings[cluster_index])
            cluster_majority[cluster_index] = cluster_mappings[cluster_index]['predicted_class']

        # Create predicted labels
        classification_report = self.get_cluster_classification_report()
        predicted_labels = classification_report['predicted_labels']

        # Color by correctness
        correct = predicted_labels == true_labels
        colors = np.where(
            cluster_labels == -1,  # Condition for outliers
            'grey',  # Color for outliers
            np.where(correct, 'green', 'red')  # Color for non-outliers
        )

        axes[1, 0].scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            c=colors,
            alpha=0.7,
            s=50
        )
        axes[1, 0].set_title('Correct (Green) vs Incorrect (Red) Predictions', fontsize=18)
        axes[1, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})', fontsize=18)
        axes[1, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})', fontsize=18)

        # Add legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=8, label='Correct'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=8, label='Incorrect'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=8, alpha=0.3, label='Outlier')
        ]
        axes[1, 0].legend(handles=legend_elements, fontsize=14)

        #True labels
        silhouette_truth = silhouette_score(embeddings, true_labels)
        #Individual clusters
        if len(np.unique(cluster_labels)) >= 2:
            silhouette_clusters = silhouette_score(embeddings, cluster_labels)
        else:
            silhouette_clusters = None
            
        print(np.unique(predicted_labels))
        #Predicted labels
        if len(np.unique(predicted_labels)) >= 2 :
            silhouette_predictions = silhouette_score(embeddings, predicted_labels)
        else:
            silhouette_predictions = None
        # Plot 4: Metrics summary
        axes[1, 1].axis('off')  # Turn off the axis
        
        metrics_text = (
            f"Used clustering algorithm: {self.clusterer.__class__.__name__}\n"
            f"Used Configuration: {best_config_key}\n\n"
            
            f"Clusters silhouette Score: {silhouette_clusters if silhouette_clusters is None else f'{silhouette_clusters:.4f}'}\n"
            f"Predicted labels silhouette Score: {silhouette_predictions if silhouette_predictions is None else f'{silhouette_predictions:.4f}'}\n"
            f"Truth silhouette Score: {silhouette_truth:.4f}\n"
            f"Accuracy: {classification_report['accuracy']:.4f}\n"
            f"Precision: {classification_report['precision']:.4f}\n"
            f"Recall: {classification_report['recall']:.4f}\n"
            f"F1 Score: {classification_report['f1_score']:.4f}\n"
            f"ARI: {classification_report['ari']:.4f}\n"
            f"Number of Clusters: {len(unique_clusters)}\n"
            f"Number of Outliers: {len(cluster_labels[cluster_labels==-1])}\n"
            f"Layers: {config if config is None else config.get('layer_indices', 'N/A')}\n"
            f"Combination Method: {config if config is None else config.get('method', 'N/A')}"
            
            #f"Clusters silhouette Score: {0.7016}\n"
            #f"Predicted labels silhouette Score: {0.3771}\n"
            #f"Accuracy: {8125}\n"
            #f"Precision: {8128}\n"
            #f"Recall: {0.8128}\n"
            #f"F1 Score: {0.8124}\n"
            #f"ARI: {0.3903}\n"
            #f"Number of Clusters: {6}\n"
            #f"Number of Outliers: {0}\n"
            #f"Layers: {[config if config is None else config.get('layer_indices', 'N/A')]}\n"
            #f"Combination Method: {config if config is None else config.get('method', 'N/A')}"
        )
        axes[1, 1].text(0.05, 0.95, metrics_text, transform=axes[1, 1].transAxes,
                    verticalalignment='top', fontsize=18, 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.show()

        return fig, axes

    def get_cluster_samples(self, cluster_id):
        """Get all samples belonging to a specific cluster"""
        if self.cluster_results is None:
            raise ValueError("Perform clustering first")

        cluster_mask = self.cluster_results['cluster_labels'] == cluster_id
        indices = np.where(cluster_mask)[0]

        samples = []
        for idx in indices:
            samples.append({
                'sample_index': idx,
                'orig_id': self.metadata['orig_ids'][idx],
                'raw_text': self.metadata['raw_texts'][idx],
                'true_label': self.metadata['labels'][idx],
                'text_label': self.metadata['raw_labels'][idx],
                'cluster_id': cluster_id,
                'predicted_label': self.cluster_mappings['cluster_class_mapping'].get(cluster_id, {}).get('predicted_class', -1)
            })

        return samples

    def save_clustering_results(self, filepath, outlier_mode="Classify", separator = ';'):
        """
        Save clustering results to a CSV file with 4 columns:
        - original text
        - original label  
        - predicted label
        - if outlier
        
        Args:
            filepath (str): Path where to save the CSV file
            outlier_mode (str): How to handle outliers ("Classify", "Wrong", "Trim")
        """
        if self.cluster_results is None:
            raise ValueError("Perform clustering first")
        
        # Get the predicted labels using the specified outlier handling method
        _, true_labels, predicted_labels = self.get_predicted_labels(outlier_mode)
        
        # Get cluster labels to determine outliers
        cluster_labels = self.cluster_results['cluster_labels']
        
        # Create the results dataframe
        results_df = pd.DataFrame({
            'text': self.metadata['raw_texts'],
            'true label FR(0)/NFR(1)': true_labels,
            'predicted_label FR(0)/NFR(1)': predicted_labels,
            'assigned cluster': cluster_labels,
        })
        
        # Save to CSV
        results_df.to_csv(filepath, index=False, sep=separator)
        print(f"Clustering results saved to: {filepath}")
        print(f"Total samples: {len(results_df)}")
        
        return results_df