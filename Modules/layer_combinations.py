import itertools
from analyzer_clusterization import ClusterAnalyzer
from sklearn.cluster import HDBSCAN
from tqdm import tqdm
from layer_functions import combine_embeddings

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed, ThreadPoolExecutor


def layer_combinations_generator(n_layers, max_layers=4, min_layers=1):
    """
    Generate layer combinations as a generator to avoid memory overload
    """
    for n in range(min_layers, min(max_layers, n_layers) + 1):
        yield from itertools.combinations(range(n_layers), n)
        
def evaluate_combination(hidden_states, layer_indices, method, metadata, scaler, clusterer):
    """
    Evaluate a single combination of layers and method
    """
    try:
        combined_emb = combine_embeddings(hidden_states, layer_indices, method)

        analyzer = ClusterAnalyzer(combined_emb, 
                                   metadata, 
                                   clusterer,
                                   scaler)
        analyzer.fit_predict()

        return {
            'analyzer': analyzer,
            'embeddings':combined_emb,
            'layer_indices': layer_indices,
            'method': method,
            'config_key': f"layers_{'_'.join(map(str, layer_indices))}_{method}",
            'success': True
        }

    except Exception as e:
        print(f"Error evaluating combination {layer_indices} with method {method}: {e}")
        return {
            'analyzer': None,
            'embeddings':None,
            'layer_indices': layer_indices,
            'method': method,
            'config_key': f"layers_{'_'.join(map(str, layer_indices))}_{method}",
            'success': False
        }

def evaluate_combination_wrapper(args):
    """
    Wrapper function for parallel execution
    """
    hidden_states, layer_indices, method, metadata, scaler, clusterer = args
    return evaluate_combination(hidden_states, layer_indices, method, metadata, scaler, clusterer)
        
def brute_force_combinations(hidden_states, metadata, metric="silhouette_score", scaler = None,
                                   max_layers=None, min_layers=1,
                                   clusterer=HDBSCAN(min_cluster_size=2, min_samples=1, cluster_selection_epsilon=0.5),
                                   combination_methods=['concat', 'sum', 'mean','max']):
    """
    Memory-efficient search using generators
    """
    n_layers = len(hidden_states)

    if max_layers is None:
        max_layers = n_layers

    best_score = -1
    best_config = None
    best_analyzer = None

    # Create the generator
    layer_combinations_gen = layer_combinations_generator(n_layers, max_layers, min_layers)

    # Calculate total combinations for progress bar
    total_combinations = 0
    for n in range(min_layers, min(max_layers, n_layers) + 1):
        for indices in itertools.combinations(range(n_layers), n):
            total_combinations = total_combinations+1

    #total_combinations = total_combinations * len(combination_methods)

    with tqdm(total=total_combinations, desc="Testing layer combinations") as pbar:
        # Use the generator instead of recreating the combinations
        for method in combination_methods:
            for layer_indices in layer_combinations_gen:
                #Combine layers into one
                results = evaluate_combination(hidden_states=hidden_states,
                                                     layer_indices=layer_indices,
                                                     method=method,
                                                     metadata=metadata,
                                                     scaler=scaler,
                                                     clusterer=clusterer)
                analyzer = results['analyzer']
                result = results['analyzer'].get_cluster_classification_report()

                #print(f"\nResult:       {metric}, {result[metric]}")
                #print(f"Best Result:  {metric}, {best_score}")
                if result[metric] > best_score:
                    print(f"\nBETTER RESULT FOUND!\nUPDATING:\n   {metric}, {best_score}\nTO:\n   {metric}: {result[metric]}")
                    best_score = result[metric]
                    best_analyzer = analyzer
                    best_config = {
                        'layer_indices': layer_indices,
                        'method': method,
                        'config_key': f"layers_{'_'.join(map(str, layer_indices))}_{method}"
                    }

                pbar.update(1)

    return best_config, best_analyzer

def brute_force_combinations_parallel(hidden_states, metadata, metric="silhouette_score", scaler=None,
                                     max_layers=None, min_layers=1,
                                     clusterer=HDBSCAN(min_cluster_size=2, min_samples=1, cluster_selection_epsilon=0.5),
                                     combination_methods=['concat', 'sum', 'mean', 'max'],
                                     n_jobs=None):
    """
    Parallel memory-efficient search using ProcessPoolExecutor
    """
    n_layers = len(hidden_states)

    if max_layers is None:
        max_layers = n_layers

    if n_jobs is None:
        n_jobs = mp.cpu_count() - 1  # Use all but one CPU core

    # Generate all combinations to test
    tasks = []
    for method in combination_methods:
        for n in range(min_layers, min(max_layers, n_layers) + 1):
            for layer_indices in itertools.combinations(range(n_layers), n):
                tasks.append((hidden_states, layer_indices, method, metadata, scaler, clusterer))

    print(f"Testing {len(tasks)} combinations with {n_jobs} parallel workers")
    
    best_score = -1
    best_result = None
    best_config = None
    best_analyzer = None

    # Process tasks in parallel
    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        # Submit all tasks
        future_to_task = {executor.submit(evaluate_combination_wrapper, task): task for task in tasks}
        
        # Process results as they complete
        with tqdm(total=len(tasks), desc="Testing combinations") as pbar:
            for future in as_completed(future_to_task):
                results = future.result()
                
                result = results['analyzer'].get_cluster_classification_report()
                
                if results['success'] and result[metric] > best_score:
                    print(f"\n🎯 BETTER RESULT FOUND! {metric}: {result[metric]:.4f}")
                    best_score = result[metric]
                    best_analyzer = results['analyzer']
                    best_config = {
                        'layer_indices': results['layer_indices'],
                        'method': results['method'],
                        'config_key': results['config_key']
                    }
                
                pbar.update(1)

    return best_config, best_analyzer

def brute_force_combinations_threaded(hidden_states, metadata, metric="silhouette_score", scaler=None,
                                     max_layers=None, min_layers=1,
                                     clusterer=HDBSCAN(min_cluster_size=2, min_samples=1, cluster_selection_epsilon=0.5),
                                     combination_methods=['concat', 'sum', 'mean', 'max'],
                                     max_workers=4):
    """
    Thread-based parallel version (good for I/O bound tasks)
    """
    n_layers = len(hidden_states)

    if max_layers is None:
        max_layers = n_layers

    # Generate all combinations
    tasks = []
    for method in combination_methods:
        for n in range(min_layers, min(max_layers, n_layers) + 1):
            for layer_indices in itertools.combinations(range(n_layers), n):
                tasks.append((hidden_states, layer_indices, method, metadata, scaler, clusterer))

    best_score = -1
    best_config = None
    best_analyzer = None
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Map tasks to executor
        future_to_task = {executor.submit(evaluate_combination_wrapper, task): task for task in tasks}
        
        with tqdm(total=len(tasks), desc="Testing combinations") as pbar:
            for future in as_completed(future_to_task):
                result = future.result()
                results.append(result)
                
                result = results['analyzer'].get_cluster_classification_report()
                
                if results['success'] and result[metric] > best_score:
                    print(f"\n🎯 Better result: {metric} = {result[metric]:.4f}")
                    best_score = result[metric]
                    best_analyzer = results['analyzer']
                    best_config = {
                        'layer_indices': results['layer_indices'],
                        'method': results['method'],
                        'config_key': results['config_key']
                    }
                
                pbar.update(1)

    return best_config, best_analyzer, results

def brute_force_combinations_batched(hidden_states, metadata, metric="silhouette_score", scaler=None,
                                    max_layers=None, min_layers=1,
                                    clusterer=HDBSCAN(min_cluster_size=2, min_samples=1, cluster_selection_epsilon=0.5),
                                    combination_methods=['concat', 'sum', 'mean', 'max'],
                                    batch_size=10, n_jobs=None):
    """
    Process combinations in batches to control memory usage
    """
    n_layers = len(hidden_states)

    if max_layers is None:
        max_layers = n_layers

    if n_jobs is None:
        n_jobs = mp.cpu_count() - 1

    # Generate all combinations
    all_tasks = []
    for method in combination_methods:
        for n in range(min_layers, min(max_layers, n_layers) + 1):
            for layer_indices in itertools.combinations(range(n_layers), n):
                all_tasks.append((hidden_states, layer_indices, method, metadata, scaler, clusterer))

    best_score = -1
    best_config = None
    best_analyzer = None

    # Process in batches
    total_batches = (len(all_tasks) + batch_size - 1) // batch_size
    
    with tqdm(total=len(all_tasks), desc="Testing combinations") as pbar:
        for batch_start in range(0, len(all_tasks), batch_size):
            batch_tasks = all_tasks[batch_start:batch_start + batch_size]
            
            with ProcessPoolExecutor(max_workers=min(n_jobs, len(batch_tasks))) as executor:
                future_to_task = {executor.submit(evaluate_combination_wrapper, task): task for task in batch_tasks}
                
                for future in as_completed(future_to_task):
                    results = future.result()
                    
                    result = results['analyzer'].get_cluster_classification_report()
                    
                    if results['success'] and result[metric] > best_score:
                        print(f"\n🎯 Better result: {metric} = {result[metric]:.4f}")
                        best_score = result[metric]
                        best_analyzer = results['analyzer']
                        best_config = {
                            'layer_indices': results['layer_indices'],
                            'method': results['method'],
                            'config_key': results['config_key']
                        }
                    
                    pbar.update(1)

    return best_config, best_analyzer