import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA
from collections import Counter
from tqdm import tqdm
import torch.nn as nn
from helper_functions import create_custom_tab_colormap as my_colormap

from helper_functions import aggregate_classes

class ClassifierEvaluator:
    def __init__(self, model, transfer_map = None, device=None):
        """
        Evaluator for trained LLM classifier
        
        Args:
            model: Trained LLMClassifier instance
            device: Device to run inference on (cuda/cpu)
        """
        self.model = model
        self.transfer_map = transfer_map
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
        if self.transfer_map == None:
            self.preds_f = self.get_preds
        else:
            self.preds_f = aggregate_classes
        
        self.predictions = None
        self.probabilities = None
        self.true_labels = None
        self.cls_embeddings = None
        self.raw_texts = None
        self.confidences = None
        self.losses = None
        
    def get_preds(self, logits, transfer_map):
        probabilities = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)
        confidences = torch.max(probabilities, dim=1)[0]
        return probabilities, preds, confidences
        
    def evaluate(self, dataloader, desc='Evaluation'):
        """
        Evaluate the model on a dataloader (similar to validate_epoch pattern)
        
        Args:
            dataloader: DataLoader with batches containing input_ids, attention_mask, labels
            desc: Description for progress bar
        """
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probabilities = []
        all_cls_embeddings = []
        all_confidences = []
        all_raw_texts = []
        batch_losses = []

        with torch.no_grad():
            eval_bar = tqdm(dataloader, desc=desc)
            for batch in eval_bar:
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                # Forward pass
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = logits['sentence_logits']

                # Calculate loss
                loss_fn = nn.CrossEntropyLoss()
                loss = loss_fn(logits, labels)
                total_loss += loss.item()
                batch_losses.append(loss.item())

                # Get probabilities and predictions
                probabilities, preds, confidences = self.preds_f(logits, self.transfer_map)

                # Extract CLS token embeddings from the last layer
                llm_outputs = self.model.LLM(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True
                )
                last_hidden_state = llm_outputs.hidden_states[-1]  # Last layer
                cls_embeddings = last_hidden_state[:, 0, :]  # CLS token

                # Store results
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_cls_embeddings.extend(cls_embeddings.cpu().numpy())
                all_confidences.extend(confidences.cpu().numpy())
                
                # Extract raw texts if available
                if 'text' in batch:
                    all_raw_texts.extend(batch['text'])

                eval_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Store results as attributes
        self.predictions = np.array(all_preds)
        self.true_labels = np.array(all_labels)
        self.probabilities = np.array(all_probabilities)
        self.cls_embeddings = np.array(all_cls_embeddings)
        self.confidences = np.array(all_confidences)
        self.raw_texts = all_raw_texts if all_raw_texts else None
        self.losses = batch_losses
        
        # Calculate basic metrics
        epoch_loss = total_loss / len(dataloader)
        epoch_acc = accuracy_score(self.true_labels, self.predictions)
        epoch_f1 = f1_score(self.true_labels, self.predictions, average='weighted')
        
        return {
            'loss': epoch_loss,
            'accuracy': epoch_acc,
            'f1_score': epoch_f1,
            'predictions': self.predictions,
            'true_labels': self.true_labels,
            'cls_embeddings': self.cls_embeddings
        }
    
    def get_detailed_predictions(self):
        """Create comprehensive prediction summary"""
        if self.predictions is None:
            raise ValueError("Run evaluation first using evaluate() method")
        
        records = []
        for i, (true_label, pred, prob) in enumerate(zip(
            self.true_labels, self.predictions, self.probabilities
        )):
            text = self.raw_texts[i] if self.raw_texts and i < len(self.raw_texts) else f"Sample_{i}"
            records.append({
                'sample_index': i,
                'raw_text': text,
                'true_label': true_label,
                'predicted_label': pred,
                'probability_class_0': prob[0],
                'probability_class_1': prob[1],
                'confidence': max(prob),
                'predicted_class_prob': prob[pred],
                'is_correct': true_label == pred,
                'text_length': len(text) if text and isinstance(text, str) else 0
            })
        
        return pd.DataFrame(records)
    
    def get_classification_metrics(self):
        """Generate comprehensive classification metrics"""
        if self.predictions is None:
            raise ValueError("Run evaluation first using evaluate() method")
        
        zero_division = 0
        
        # Basic metrics
        accuracy = accuracy_score(self.true_labels, self.predictions)
        precision = precision_score(self.true_labels, self.predictions, 
                                  zero_division=zero_division, average='weighted')
        recall = recall_score(self.true_labels, self.predictions, 
                            zero_division=zero_division, average='weighted')
        f1 = f1_score(self.true_labels, self.predictions, 
                     zero_division=zero_division, average='weighted')
        
        # Per-class metrics
        precision_per_class = precision_score(self.true_labels, self.predictions, 
                                           zero_division=zero_division, average=None)
        recall_per_class = recall_score(self.true_labels, self.predictions, 
                                      zero_division=zero_division, average=None)
        f1_per_class = f1_score(self.true_labels, self.predictions, 
                              zero_division=zero_division, average=None)
        
        # Detailed classification report
        class_report = classification_report(self.true_labels, self.predictions, 
                                           zero_division=zero_division)
        
        # Loss statistics
        loss_stats = {
            'mean_loss': np.mean(self.losses) if self.losses else 0,
            'std_loss': np.std(self.losses) if self.losses else 0,
            'min_loss': np.min(self.losses) if self.losses else 0,
            'max_loss': np.max(self.losses) if self.losses else 0
        }
        
        return {
            'loss_stats': loss_stats,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'detailed_report': class_report,
            'confusion_matrix': confusion_matrix(self.true_labels, self.predictions),
            'confidence_analysis': {
                'mean_confidence': np.mean(self.confidences),
                'std_confidence': np.std(self.confidences),
                'min_confidence': np.min(self.confidences),
                'max_confidence': np.max(self.confidences)
            },
            'class_distribution': {
                'true': dict(Counter(self.true_labels.tolist())),
                'predicted': dict(Counter(self.predictions.tolist()))
            }
        }
    
    def analyze_prediction_quality(self):
        """Enhanced prediction quality analysis"""
        df = self.get_detailed_predictions()
        metrics = self.get_classification_metrics()
        
        # Error analysis
        error_df = df[~df['is_correct']]
        correct_df = df[df['is_correct']]
        
        error_analysis = {
            'total_errors': len(error_df),
            'error_rate': len(error_df) / len(df),
            'avg_confidence_errors': error_df['confidence'].mean() if len(error_df) > 0 else 0,
            'avg_confidence_correct': correct_df['confidence'].mean() if len(correct_df) > 0 else 0,
            'common_error_patterns': self._analyze_error_patterns(error_df)
        }
        
        # Confidence analysis by class
        confidence_by_class = {}
        for class_label in np.unique(self.true_labels):
            class_mask = self.true_labels == class_label
            confidence_by_class[class_label] = {
                'mean': np.mean(self.confidences[class_mask]),
                'std': np.std(self.confidences[class_mask]),
                'count': np.sum(class_mask)
            }
        
        return {
            'predictions_dataframe': df,
            'classification_metrics': metrics,
            'error_analysis': error_analysis,
            'confidence_by_class': confidence_by_class,
            'error_samples': error_df,
            'loss_progression': self.losses
        }
    
    def _analyze_error_patterns(self, error_df):
        """Analyze patterns in misclassified samples"""
        if len(error_df) == 0:
            return {}
        
        df = self.get_detailed_predictions()
        
        patterns = {
            'common_true_pred_combinations': error_df.groupby(['true_label', 'predicted_label']).size().to_dict(),
            'avg_confidence_by_error_type': error_df.groupby(['true_label', 'predicted_label'])['confidence'].mean().to_dict(),
            'text_length_analysis': {
                'mean_length_errors': error_df['text_length'].mean(),
                'mean_length_all': df['text_length'].mean()
            }
        }
        return patterns
    
    def print_detailed_report(self):
        """Print a comprehensive evaluation report"""
        analysis = self.analyze_prediction_quality()
        metrics = analysis['classification_metrics']
        error_analysis = analysis['error_analysis']
        
        print("=" * 80)
        print("CLASSIFIER EVALUATION REPORT")
        print("=" * 80)
        
        # Model and data overview
        print(f"\n📊 MODEL AND DATA OVERVIEW:")
        print(f"   Total samples: {len(self.true_labels)}")
        print(f"   Number of classes: {len(np.unique(self.true_labels))}")
        print(f"   True class distribution: {metrics['class_distribution']['true']}")
        print(f"   Predicted class distribution: {metrics['class_distribution']['predicted']}")
        
        # Loss statistics
        loss_stats = metrics['loss_stats']
        print(f"\n📉 LOSS STATISTICS:")
        print(f"   Mean loss: {loss_stats['mean_loss']:.4f}")
        print(f"   Loss std: {loss_stats['std_loss']:.4f}")
        print(f"   Min loss: {loss_stats['min_loss']:.4f}")
        print(f"   Max loss: {loss_stats['max_loss']:.4f}")
        
        # Performance metrics
        print(f"\n🎯 PERFORMANCE METRICS:")
        print(f"   Accuracy: {metrics['accuracy']:.4f}")
        print(f"   F1-Score: {metrics['f1_score']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall: {metrics['recall']:.4f}")
        
        # Per-class metrics
        print(f"\n📈 PER-CLASS METRICS:")
        for i, (prec, rec, f1) in enumerate(zip(
            metrics['precision_per_class'], 
            metrics['recall_per_class'], 
            metrics['f1_per_class']
        )):
            print(f"   Class {i}: Precision={prec:.4f}, Recall={rec:.4f}, F1={f1:.4f}")
        
        # Confidence analysis
        conf_analysis = metrics['confidence_analysis']
        print(f"\n🎲 CONFIDENCE ANALYSIS:")
        print(f"   Mean confidence: {conf_analysis['mean_confidence']:.4f}")
        print(f"   Confidence std: {conf_analysis['std_confidence']:.4f}")
        print(f"   Min confidence: {conf_analysis['min_confidence']:.4f}")
        print(f"   Max confidence: {conf_analysis['max_confidence']:.4f}")
        
        # Error analysis
        print(f"\n❌ ERROR ANALYSIS:")
        print(f"   Total errors: {error_analysis['total_errors']}")
        print(f"   Error rate: {error_analysis['error_rate']:.4f}")
        print(f"   Avg confidence on errors: {error_analysis['avg_confidence_errors']:.4f}")
        print(f"   Avg confidence on correct: {error_analysis['avg_confidence_correct']:.4f}")
        
        # Detailed classification report
        print(f"\n📋 DETAILED CLASSIFICATION REPORT:")
        print(metrics['detailed_report'])
        
        print("=" * 80)
    
    def visualize_results(self, title_suffix=""):
        """Visualize classification results with CLS token embeddings"""
        if self.cls_embeddings is None or self.true_labels is None:
            raise ValueError("Run evaluation first and ensure labels are available")
        
        # Reduce dimensionality for visualization
        pca = PCA(n_components=2)
        embeddings_2d = pca.fit_transform(self.cls_embeddings)
        explained_variance = pca.explained_variance_ratio_.sum()
        
        # Create figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Prep colormaps
        unique_preds_num = len(np.unique(self.predictions))
        unique_labels_num = len(np.unique(self.true_labels))
        
        preds_cm = my_colormap(unique_preds_num) 
        truth_cm = my_colormap(unique_labels_num)
        
        # Plot 1: Predicted labels
        scatter1 = axes[0, 0].scatter(
            embeddings_2d[:, 0], embeddings_2d[:, 1],
            c=self.predictions, cmap=preds_cm, alpha=0.7, s=50
        )
        axes[0, 0].set_title('Predicted Labels', fontsize=18)
        axes[0, 0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})', fontsize=18)
        axes[0, 0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})', fontsize=18)
        cbar1 = plt.colorbar(scatter1, ax=axes[0, 0], label='Predicted Label')
        cbar1.set_label('Predicted Label', fontsize=14)  # Colorbar label
        
        # Plot 2: True labels
        scatter2 = axes[0, 1].scatter(
            embeddings_2d[:, 0], 
            embeddings_2d[:, 1],
            c=self.true_labels, 
            cmap=truth_cm, alpha=0.7, s=50
        )
        axes[0, 1].set_title(f'True Labels\nPCA Explained Variance: {explained_variance:.3f}', fontsize=18)
        axes[0, 1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})', fontsize=18)
        axes[0, 1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})', fontsize=18)
        cbar2 = plt.colorbar(scatter2, ax=axes[0, 1], label='True Label')
        cbar2.set_label('True Label', fontsize=14)  # Colorbar label
        
        # Plot 3: Correct vs incorrect predictions
        correct = self.predictions == self.true_labels
        colors = np.where(correct, 'green', 'red')
        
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
            Line2D([0], [0], marker='o', color='w', markerfacecolor='green', 
                   markersize=8, label='Correct'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                   markersize=8, label='Incorrect')
        ]
        axes[1, 0].legend(handles=legend_elements, fontsize=14)
        
        # Plot 4: Metrics summary
        axes[1, 1].axis('off')
        metrics = self.get_classification_metrics()
        
        metrics_text = (
            f"Classifier Evaluation Results{title_suffix}\n\n"
            f"Accuracy: {metrics['accuracy']:.4f}\n"
            f"F1 Score: {metrics['f1_score']:.4f}\n"
            f"Mean Loss: {metrics['loss_stats']['mean_loss']:.4f}\n"
            f"Mean Confidence: {metrics['confidence_analysis']['mean_confidence']:.4f}\n"
            f"CLS Embedding Dim: {self.cls_embeddings.shape[1]}\n"
            f"PCA Explained Variance: {explained_variance:.3f}"
        )
        axes[1, 1].text(0.05, 0.95, metrics_text, transform=axes[1, 1].transAxes,
                       verticalalignment='top', fontsize=18,
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.show()
        
        return fig, axes
    
    def get_high_confidence_errors(self, confidence_threshold=0.9):
        """Get misclassified samples with high confidence (potential model issues)"""
        df = self.get_detailed_predictions()
        high_conf_errors = df[(~df['is_correct']) & (df['confidence'] > confidence_threshold)]
        return high_conf_errors
    
    def get_low_confidence_correct(self, confidence_threshold=0.6):
        """Get correctly classified samples with low confidence (potential luck)"""
        df = self.get_detailed_predictions()
        low_conf_correct = df[(df['is_correct']) & (df['confidence'] < confidence_threshold)]
        return low_conf_correct

def evaluate_classifier(model, dataloader, device=None, title_suffix=""):
    """
    Evaluate a trained classifier model with a dataloader
    
    Args:
        model: Trained LLMClassifier
        dataloader: DataLoader with tokenized data
        device: Device for inference
        title_suffix: Optional title suffix for visualization
    
    Returns:
        Dictionary with evaluation results
    """
    evaluator = ClassifierEvaluator(model, device)
    
    # Run evaluation (similar to validate_epoch)
    basic_results = evaluator.evaluate(dataloader, desc='Evaluation')
    
    # Get comprehensive analysis
    analysis = evaluator.analyze_prediction_quality()
    
    return {
        'evaluator': evaluator,
        'basic_metrics': basic_results,
        'detailed_analysis': analysis,
        'predictions': evaluator.predictions,
        'probabilities': evaluator.probabilities,
        'cls_embeddings': evaluator.cls_embeddings,
        'success': True
    }