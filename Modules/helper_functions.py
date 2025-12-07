import sys
from pympler import asizeof
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from sklearn.datasets import make_moons, make_blobs
from pympler import classtracker

# Set all random seeds
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    np.random.seed(seed)
    np.random.RandomState(seed)
    random.seed(seed)

def simple_dataset():
    X_moons, _ = make_moons(n_samples=350, noise=0.1, random_state=214)
    X_blobs, _ = make_blobs(n_samples=50, centers=[[-0.5,-0.5]], cluster_std=[0.1], random_state=214)
    X_noise = np.random.uniform(low=-1.5, high=2.0, size=(100,2))

    X_vectors = np.vstack([X_moons, X_blobs, X_noise])
    return X_vectors

# Custom colormap for display
def create_custom_tab_colormap(n_colors, colormaps=None):
    """
    Create a custom tab colormap with exactly n_colors by cycling through multiple colormaps
    
    Args:
        n_colors: Number of distinct colors needed
        colormaps: List of colormap names to use. If None, uses a sensible default sequence.
    
    Returns:
        matplotlib.colors.ListedColormap with n_colors distinct colors
    """
    if colormaps is None:
        # Default sequence of qualitative colormaps that work well together
        colormaps = ['tab10', 'tab20', 'tab20b', 'tab20c', 'Set3', 'Set2', 'Set1', 'Pastel1', 'Pastel2']
    
    all_colors = []
    
    for cmap_name in colormaps:
        if len(all_colors) >= n_colors:
            break
            
        try:
            base_cmap = plt.get_cmap(cmap_name)
            # Get all colors from this colormap
            cmap_colors = [base_cmap(i) for i in range(base_cmap.N)]
            all_colors.extend(cmap_colors)
        except ValueError:
            print(f"Warning: Colormap '{cmap_name}' not found, skipping")
            continue
    
    # If we still don't have enough colors, cycle through what we have
    if len(all_colors) < n_colors:
        needed = n_colors - len(all_colors)
        cycle_colors = all_colors.copy()
        for i in range(needed):
            all_colors.append(cycle_colors[i % len(cycle_colors)])
    
    # Take exactly n_colors (remove duplicates while preserving order)
    unique_colors = []
    seen_colors = set()
    
    for color in all_colors:
        # Round to avoid floating point precision issues
        color_key = tuple(round(c, 3) for c in color[:3])  # Only RGB, ignore alpha
        if color_key not in seen_colors:
            seen_colors.add(color_key)
            unique_colors.append(color)
        
        if len(unique_colors) >= n_colors:
            break
    
    return mcolors.ListedColormap(unique_colors[:n_colors])

# Aggregate classes for classification on a less detailed dataset
def aggregate_classes(logits, transfer_map):
    """
    Generic aggregation from N source classes to M target classes
    
    Args:
        logits: Tensor of shape [batch_size, num_source_classes]
        transfer_map: Dict mapping {source_class_index: target_class_index}
        
    Returns:
        target_preds: Tensor of shape [batch_size] with target class predictions
        target_confidences: Tensor of shape [batch_size] with confidence scores
        target_probs: Tensor of shape [batch_size, num_target_classes] with probabilities
    """
    probabilities = torch.softmax(logits, dim=1)
    num_source_classes = logits.shape[1]
        
    # Validate transfer map covers all source classes
    source_classes_covered = set(transfer_map.keys())
    expected_sources = set(range(num_source_classes))
    
    missing = expected_sources - source_classes_covered
    if len(missing) != 0:
        raise ValueError(f"Transfer map missing source classes: {missing}")
        
    target_classes = set(transfer_map.values())
    num_target_classes = max(target_classes) + 1 #starting from 0
                
    # Create target probability matrix
    target_probs = torch.zeros((logits.shape[0], num_target_classes),
                                device=logits.device)
        
    # Sum probabilities
    for src_class, target_class in transfer_map.items():
        if target_class >= num_target_classes:
            raise ValueError(f"Invalid target class {target_class} in transfer map")
        target_probs[:, target_class] += probabilities[:, src_class]
        
    # Validate probabilities sum to ~1.0 (accounting for floating point errors)
    prob_sums = target_probs.sum(dim=1)
    if not torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-5):
        print(f"Warning: Target probabilities don't sum to 1.0. Mean sum: {prob_sums.mean():.6f}")
        
    # Get predictions and confidences
    target_preds = torch.argmax(target_probs, dim=1)
    target_confidences = torch.max(target_probs, dim=1)[0]
        
    return target_probs, target_preds, target_confidences  # ← Fixed order!

# Get memory footpring of an object
def get_memory_footprint(obj, method='pympler'):
    """Get memory footprint of an object using different methods"""
    
    if method == 'sys':
        return sys.getsizeof(obj)
    
    elif method == 'pympler':
        return asizeof.asizeof(obj)
    # For complex analysis
    elif method == 'detailed':
        sys.getsizeof(obj)
        tracker = classtracker.ClassTracker()
        tracker.track_object(obj)
        tracker.create_snapshot()
        tracker.stats.print_summary()
        return asizeof.asizeof(obj)

# Display CUDA status
def cuda_status():
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA device count: {torch.cuda.device_count()}")
    print(f"Current device: {torch.cuda.current_device()}")
    print(f"Device name: {torch.cuda.get_device_name()}")

    # Check memory
    if torch.cuda.is_available():
        print(f"Allocated memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
        print(f"Cached memory: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")