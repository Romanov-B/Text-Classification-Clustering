import re
import numpy as np

def enhance_embeddings_with_keyword_features(embeddings, texts, keyword_sets):
    """
    Enhance embeddings with keyword-based features for clustering
    
    Args:
        embeddings: Your existing embeddings (from RoBERTa + POS)
        texts: List of original requirement texts
        keyword_sets: Dict of your keyword categories
    
    Returns:
        Enhanced embeddings ready for clustering
    """
    keyword_features = []
    
    num_layers, num_samples, feature_dim = embeddings.shape
    
    for text in texts:
        words = re.findall(r'\b\w+\b', text.lower())
        
        # Calculate keyword presence features
        features = []
        
        # Binary features for each keyword category
        features.append(1 if any(word in keyword_sets['V_ACT'] for word in words) else 0)
        features.append(1 if any(word in keyword_sets['V_CON'] for word in words) else 0)
        features.append(1 if any(word in keyword_sets['A_QUAL'] for word in words) else 0)
        
        # Count features
        #features.append(sum(1 for word in words if word in keyword_sets['V_ACT']))
        #features.append(sum(1 for word in words if word in keyword_sets['V_CON']))
        #features.append(sum(1 for word in words if word in keyword_sets['A_QUAL']))
        
        # Ratio features
        #total_words = len(words) if len(words) > 0 else 1
        #features.append(sum(1 for word in words if word in keyword_sets['V_ACT']) / total_words)
        #features.append(sum(1 for word in words if word in keyword_sets['V_CON']) / total_words)
        #features.append(sum(1 for word in words if word in keyword_sets['A_QUAL']) / total_words)
        
        keyword_features.append(features)
    
    # Convert to numpy and combine with embeddings
    keyword_features = np.array(keyword_features)
    
    # Normalize keyword features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    keyword_features = scaler.fit_transform(keyword_features)
    
    # Combine with original embeddings (you can adjust the weighting)
    # Expand keyword features to match embedding dimensions
    # Repeat keyword features for each layer
    keyword_features_expanded = np.repeat(keyword_features[np.newaxis, :, :], num_layers, axis=0)
    
    # Combine with original embeddings
    enhanced_embeddings = np.concatenate([embeddings, keyword_features_expanded], axis=2)
    
    print(f"Original embeddings shape: {embeddings.shape}")
    print(f"Keyword features shape: {keyword_features.shape}")
    print(f"Enhanced embeddings shape: {enhanced_embeddings.shape}")
    
    return enhanced_embeddings, keyword_features


#Metadata approach
def create_clustering_metadata(texts, keyword_sets):
    """
    Create metadata for cluster interpretation
    """
    metadata = []
    
    for text in texts:
        words = re.findall(r'\b\w+\b', text.lower())
        
        text_metadata = {
            'text': text,
            'has_v_act': any(word in keyword_sets['V_ACT'] for word in words),
            'has_v_con': any(word in keyword_sets['V_CON'] for word in words),
            'has_a_qual': any(word in keyword_sets['A_QUAL'] for word in words),
            'v_act_count': sum(1 for word in words if word in keyword_sets['V_ACT']),
            'v_con_count': sum(1 for word in words if word in keyword_sets['V_CON']),
            'a_qual_count': sum(1 for word in words if word in keyword_sets['A_QUAL']),
            'v_act_words': [word for word in words if word in keyword_sets['V_ACT']],
            'v_con_words': [word for word in words if word in keyword_sets['V_CON']],
            'a_qual_words': [word for word in words if word in keyword_sets['A_QUAL']]
        }
        metadata.append(text_metadata)
    
    return metadata
# Usage in clustering analysis
def analyze_clusters_with_keywords(cluster_labels, metadata):
    """
    Analyze what keywords characterize each cluster
    """
    unique_clusters = np.unique(cluster_labels)
    
    for cluster_id in unique_clusters:
        cluster_mask = cluster_labels == cluster_id
        cluster_metadata = [metadata[i] for i in range(len(metadata)) if cluster_mask[i]]
        
        print(f"\n=== Cluster {cluster_id} (size: {len(cluster_metadata)}) ===")
        
        # Calculate keyword statistics for this cluster
        v_act_percent = sum(m['has_v_act'] for m in cluster_metadata) / len(cluster_metadata)
        v_con_percent = sum(m['has_v_con'] for m in cluster_metadata) / len(cluster_metadata)
        a_qual_percent = sum(m['has_a_qual'] for m in cluster_metadata) / len(cluster_metadata)
        
        print(f"V-ACT keywords: {v_act_percent:.1%}")
        print(f"V-CON keywords: {v_con_percent:.1%}")
        print(f"A-QUAL keywords: {a_qual_percent:.1%}")
        
        # Show most common keywords in this cluster
        all_v_act = [word for m in cluster_metadata for word in m['v_act_words']]
        all_v_con = [word for m in cluster_metadata for word in m['v_con_words']]
        all_a_qual = [word for m in cluster_metadata for word in m['a_qual_words']]
        
        from collections import Counter
        print(f"Top V-ACT: {Counter(all_v_act).most_common(3)}")
        print(f"Top V-CON: {Counter(all_v_con).most_common(3)}")
        print(f"Top A-QUAL: {Counter(all_a_qual).most_common(3)}")