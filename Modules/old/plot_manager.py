import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from config import Config

class PlotManager:
    """Manages visualization and plotting operations with proper layout"""
    
    @staticmethod
    def create_paginated_plots(layer_embeddings, clusters, requirements, plots_per_page=Config.PLOTS_PER_PAGE):
        """Create multiple plot pages to avoid overcrowding with proper spacing"""
        layer_keys = list(layer_embeddings.keys())
        total_pages = (len(layer_keys) + plots_per_page - 1) // plots_per_page
        
        for page in range(total_pages):
            start_idx = page * plots_per_page
            end_idx = min((page + 1) * plots_per_page, len(layer_keys))
            current_layers = layer_keys[start_idx:end_idx]
            
            # Create figure with appropriate size and spacing
            fig, axes = plt.subplots(2, 2, figsize=(16, 14))
            axes = axes.flatten()
            
            # Add overall title for the page
            fig.suptitle(f'Layer-wise Embedding Visualization - Page {page + 1}/{total_pages}', 
                        fontsize=16, fontweight='bold', y=0.98)
            
            for i, layer_key in enumerate(current_layers):
                embeddings = layer_embeddings[layer_key]
                ax = axes[i]
                
                # Apply PCA for visualization
                pca = PCA(n_components=2)
                pca_result = pca.fit_transform(embeddings)
                
                # Create scatter plot with better styling
                scatter = ax.scatter(
                    pca_result[:, 0], pca_result[:, 1],
                    c=clusters, cmap='tab10', alpha=0.8, s=80, edgecolors='w', linewidth=0.5
                )
                
                layer_num = layer_key.split('_')[1]
                variance = pca.explained_variance_ratio_.sum()
                
                # Improved title and labels
                ax.set_title(f'Layer {layer_num}\nExplained Variance: {variance:.3f}', 
                           fontsize=12, fontweight='bold', pad=15)
                ax.set_xlabel('Principal Component 1', fontsize=10)
                ax.set_ylabel('Principal Component 2', fontsize=10)
                
                # Better grid and aesthetics
                ax.grid(True, alpha=0.2, linestyle='--')
                ax.tick_params(axis='both', which='major', labelsize=9)
                
                # Add colorbar for the first plot on each page
                if i == 0:
                    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
                    cbar.set_label('Cluster', fontsize=10)
            
            # Hide unused subplots completely
            for j in range(len(current_layers), len(axes)):
                fig.delaxes(axes[j])
            
            # Adjust layout with more padding
            plt.tight_layout(rect=[0, 0, 1, 0.96])  # Leave space for suptitle
            plt.subplots_adjust(wspace=0.3, hspace=0.4)  # Increase spacing between subplots
            plt.show()
    
    @staticmethod
    def create_single_plot_per_figure(layer_embeddings, clusters, requirements):
        """Alternative: Create one plot per figure to avoid overlapping"""
        layer_keys = list(layer_embeddings.keys())
        
        for layer_key in layer_keys:
            embeddings = layer_embeddings[layer_key]
            
            # Create individual figure for each layer
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Apply PCA for visualization
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(embeddings)
            
            # Create scatter plot
            scatter = ax.scatter(
                pca_result[:, 0], pca_result[:, 1],
                c=clusters, cmap='viridis', alpha=0.7, s=60
            )
            
            layer_num = layer_key.split('_')[1]
            variance = pca.explained_variance_ratio_.sum()
            
            ax.set_title(f'Layer {layer_num} - Explained Variance: {variance:.3f}', 
                       fontsize=14, fontweight='bold')
            ax.set_xlabel('Principal Component 1')
            ax.set_ylabel('Principal Component 2')
            ax.grid(True, alpha=0.3)
            
            # Add colorbar
            cbar = plt.colorbar(scatter)
            cbar.set_label('Cluster')
            
            plt.tight_layout()
            plt.show()
    
    @staticmethod
    def create_grid_plot(layer_embeddings, clusters, requirements):
        """Create a single grid plot with all layers"""
        layer_keys = list(layer_embeddings.keys())
        n_layers = len(layer_keys)
        
        # Calculate grid size
        n_cols = 3
        n_rows = (n_layers + n_cols - 1) // n_cols
        
        # Create large figure
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 6 * n_rows))
        
        # Flatten axes if needed
        if n_rows > 1:
            axes = axes.flatten()
        else:
            axes = [axes] if n_cols == 1 else axes
        
        fig.suptitle('Layer-wise Embedding Visualizations', fontsize=16, fontweight='bold')
        
        for i, layer_key in enumerate(layer_keys):
            embeddings = layer_embeddings[layer_key]
            ax = axes[i]
            
            # Apply PCA for visualization
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(embeddings)
            
            # Create scatter plot
            scatter = ax.scatter(
                pca_result[:, 0], pca_result[:, 1],
                c=clusters, cmap='tab10', alpha=0.7, s=50
            )
            
            layer_num = layer_key.split('_')[1]
            variance = pca.explained_variance_ratio_.sum()
            
            ax.set_title(f'Layer {layer_num} (Variance: {variance:.3f})', fontsize=11)
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            ax.grid(True, alpha=0.2)
        
        # Hide unused subplots
        for j in range(len(layer_keys), len(axes)):
            axes[j].set_visible(False)
        
        plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust for suptitle
        plt.subplots_adjust(wspace=0.4, hspace=0.6)  # Increase spacing
        plt.show()
    
    @staticmethod
    def plot_metrics_dashboard(metrics, interpretation):
        """Create a dashboard showing clustering metrics with better layout"""
        # Create figure with specific size
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Left panel: Metrics table
        metrics_data = [
            ['Silhouette Score', f"{metrics['silhouette']:.3f}", interpretation['quality']],
            ['Calinski-Harabasz', f"{metrics['calinski_harabasz']:.1f}", 'Higher better'],
            ['Davies-Bouldin', f"{metrics['davies_bouldin']:.3f}", 'Lower better']
        ]
        
        if 'min_center_distance' in metrics:
            metrics_data.append(['Min Center Distance', f"{metrics['min_center_distance']:.3f}", 'Larger better'])
        
        # Create table with better formatting
        table = axes[0].table(
            cellText=metrics_data, 
            loc='center', 
            cellLoc='left',
            colLabels=['Metric', 'Value', 'Interpretation']
        )
        
        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2.5)
        
        # Style table cells
        for (i, j), cell in table.get_celld().items():
            if i == 0:  # Header row
                cell.set_text_props(weight='bold', color='white')
                cell.set_facecolor('#4C72B0')
            else:
                cell.set_facecolor('#f9f9f9')
        
        axes[0].set_title('Cluster Quality Metrics', fontsize=14, fontweight='bold', pad=20)
        axes[0].axis('off')
        
        # Right panel: Recommendations
        rec_text = f"📊 Cluster Quality: {interpretation['quality']}\n\n"
        
        if interpretation['recommendations']:
            rec_text += "💡 Recommendations:\n\n"
            for rec in interpretation['recommendations']:
                rec_text += f"• {rec}\n"
        else:
            rec_text += "✅ Clustering results are satisfactory. No recommendations needed."
        
        # Add text with better formatting
        axes[1].text(
            0.05, 0.5, rec_text, 
            transform=axes[1].transAxes, 
            fontsize=12,
            verticalalignment='center',
            linespacing=1.5,
            bbox=dict(boxstyle="round", facecolor="#FFF2CC", alpha=0.8, edgecolor="#D6B656")
        )
        axes[1].set_title('Analysis & Recommendations', fontsize=14, fontweight='bold', pad=20)
        axes[1].axis('off')
        
        # Add overall title
        plt.suptitle('Clustering Performance Dashboard', fontsize=16, fontweight='bold')
        
        # Adjust layout
        plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for suptitle
        plt.subplots_adjust(wspace=0.2)  # Space between subplots
        
        plt.show()
    
    @staticmethod
    def plot_cluster_distribution(results):
        """Plot the distribution of requirements across clusters"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Count requirements by type
        cluster_counts = results['Predicted_Type'].value_counts()
        
        # Create bar plot
        bars = ax.bar(cluster_counts.index, cluster_counts.values, 
                     color=['#4C72B0', '#55A868'], alpha=0.8)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                   f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_title('Distribution of Requirements by Type', fontsize=14, fontweight='bold')
        ax.set_ylabel('Number of Requirements')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.show()

# Example usage in your main code:
if __name__ == "__main__":
    # Sample usage
    layer_embeddings = {
        'layer_0': np.random.rand(10, 768),
        'layer_4': np.random.rand(10, 768), 
        'layer_8': np.random.rand(10, 768),
        'layer_12': np.random.rand(10, 768)
    }
    clusters = np.random.randint(0, 2, 10)
    requirements = [f"Req {i}" for i in range(10)]
    
    # Try different plotting methods:
    print("Method 1: Paginated plots")
    PlotManager.create_paginated_plots(layer_embeddings, clusters, requirements)
    
    print("Method 2: Single plots per figure") 
    PlotManager.create_single_plot_per_figure(layer_embeddings, clusters, requirements)
    
    print("Method 3: Grid plot")
    PlotManager.create_grid_plot(layer_embeddings, clusters, requirements)