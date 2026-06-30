import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model(model, X_test, y_test, model_name='Model'):
    """
    Evaluate model performance with multiple metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
    }
    
    if y_pred_proba is not None:
        metrics['ROC-AUC'] = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\n{'='*50}")
    print(f"Model Evaluation: {model_name}")
    print(f"{'='*50}")
    
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, model_name)
    
    return metrics, y_pred, y_pred_proba

def plot_confusion_matrix(cm, model_name):
    """
    Plot confusion matrix
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{model_name.replace(" ", "_")}.png')
    plt.show()

def compare_models(all_models, X_test, y_test):
    """
    Compare all trained models
    """
    results = []
    
    for name, model in all_models.items():
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        model_metrics = {
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
        }
        
        if y_pred_proba is not None:
            model_metrics['ROC-AUC'] = roc_auc_score(y_test, y_pred_proba)
        
        results.append(model_metrics)
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results)
    
    # Sort by Accuracy (best first)
    comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
    
    print("\n" + "="*70)
    print("Model Comparison (Best to Worst)")
    print("="*70)
    print(comparison_df.to_string(index=False))
    
    # Plot comparison
    plot_model_comparison(comparison_df)
    
    return comparison_df

def plot_model_comparison(comparison_df):
    """
    Plot model comparison bar chart
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    if 'ROC-AUC' in comparison_df.columns:
        metrics.append('ROC-AUC')
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
    
    for i, metric in enumerate(metrics):
        axes[i].bar(comparison_df['Model'], comparison_df[metric])
        axes[i].set_title(f'{metric}')
        axes[i].set_xticklabels(comparison_df['Model'], rotation=45, ha='right')
        axes[i].set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png')
    plt.show()