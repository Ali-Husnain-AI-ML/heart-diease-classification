import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             confusion_matrix, roc_curve, auc, classification_report,
                             f1_score)
import warnings

warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def load_data_and_models():

    print("=" * 80)
    print("LOADING DATA AND MODELS")
    print("=" * 80)

    X_test = np.load('X_test.npy')
    y_test = np.load('y_test.npy')

    model_names = ['logistic_regression', 'knn', 'svm',
                   'random_forest', 'ann']

    models = {}
    display_names = {
        'logistic_regression': 'Logistic Regression',
        'knn': 'KNN',
        'svm': 'SVM',
        'random_forest': 'Random Forest',
        'ann': 'ANN'
    }

    for model_name in model_names:
        filename = f"model_{model_name}.pkl"
        try:
            with open(filename, 'rb') as f:
                model_info = pickle.load(f)
                models[display_names[model_name]] = model_info
                print(f" Loaded: {display_names[model_name]}")
        except FileNotFoundError:
            print(f" Warning: {filename} not found")

    print(f"\nTest set shape: {X_test.shape}")
    print(f"Number of models loaded: {len(models)}")

    return X_test, y_test, models

def calculate_metrics(y_true, y_pred, y_pred_proba=None):

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall (TPR)': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
        'Specificity (TNR)': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'False Positive Rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'False Negative Rate': fn / (fn + tp) if (fn + tp) > 0 else 0,
        'Positive Predictive Value': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'Negative Predictive Value': tn / (tn + fn) if (tn + fn) > 0 else 0,
        'True Positives': int(tp),
        'True Negatives': int(tn),
        'False Positives': int(fp),
        'False Negatives': int(fn)
    }

    if y_pred_proba is not None:
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        metrics['ROC-AUC'] = auc(fpr, tpr)
        metrics['FPR_curve'] = fpr
        metrics['TPR_curve'] = tpr

    return metrics

def evaluate_all_models(X_test, y_test, models):

    print("\n" + "=" * 80)
    print("EVALUATING ALL MODELS")
    print("=" * 80)

    results = {}

    for model_name, model_info in models.items():
        print(f"\nEvaluating {model_name}...")

        model = model_info['model']

        y_pred = model.predict(X_test)

        try:
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        except:
            y_pred_proba = None

        metrics = calculate_metrics(y_test, y_pred, y_pred_proba)

        metrics['Training Time'] = model_info['training_time']
        metrics['Memory Used'] = model_info['memory_used']
        metrics['Best Params'] = model_info['best_params']

        results[model_name] = metrics

        print(f"  Accuracy: {metrics['Accuracy']:.4f}")
        print(f"  Precision: {metrics['Precision']:.4f}")
        print(f"  Recall: {metrics['Recall (TPR)']:.4f}")
        if 'ROC-AUC' in metrics:
            print(f"  ROC-AUC: {metrics['ROC-AUC']:.4f}")

    return results


def plot_confusion_matrices(X_test, y_test, models):

    print("\n" + "=" * 80)
    print("GENERATING CONFUSION MATRICES")
    print("=" * 80)

    n_models = len(models)
    n_cols = 3
    n_rows = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 12))
    axes = axes.ravel()

    for idx, (model_name, model_info) in enumerate(models.items()):
        model = model_info['model']
        y_pred = model.predict(X_test)

        cm = confusion_matrix(y_test, y_pred)

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    cbar_kws={'label': 'Count'},
                    xticklabels=['No Disease', 'Disease'],
                    yticklabels=['No Disease', 'Disease'])

        axes[idx].set_title(f'{model_name}\nAccuracy: {accuracy_score(y_test, y_pred):.4f}',
                            fontsize=14, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontsize=12, fontweight='bold')
        axes[idx].set_xlabel('Predicted Label', fontsize=12, fontweight='bold')

    axes[-1].axis('off')

    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
    print(" Saved: confusion_matrices.png")
    plt.close()

def plot_roc_curves(results):

    print("\n" + "=" * 80)
    print("GENERATING ROC CURVES")
    print("=" * 80)

    plt.figure(figsize=(12, 8))

    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']

    for idx, (model_name, metrics) in enumerate(results.items()):
        if 'FPR_curve' in metrics and 'TPR_curve' in metrics:
            plt.plot(metrics['FPR_curve'], metrics['TPR_curve'],
                     label=f"{model_name} (AUC = {metrics['ROC-AUC']:.4f})",
                     linewidth=2.5, color=colors[idx % len(colors)])

    plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    plt.title('ROC Curves - Model Comparison', fontsize=16, fontweight='bold', pad=20)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    print(" Saved: roc_curves.png")
    plt.close()

def plot_metrics_comparison(results):

    print("\n" + "=" * 80)
    print("GENERATING METRICS COMPARISON")
    print("=" * 80)

    model_names = list(results.keys())
    metrics_to_plot = ['Accuracy', 'Precision', 'Recall (TPR)', 'F1-Score']

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.ravel()

    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']

    for idx, metric in enumerate(metrics_to_plot):
        values = [results[model][metric] for model in model_names]

        bars = axes[idx].bar(range(len(model_names)), values, color=colors,
                             edgecolor='black', linewidth=1.5, alpha=0.8)

        axes[idx].set_xlabel('Models', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel(metric, fontsize=12, fontweight='bold')
        axes[idx].set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
        axes[idx].set_xticks(range(len(model_names)))
        axes[idx].set_xticklabels(model_names, rotation=45, ha='right')
        axes[idx].set_ylim([0, 1.1])
        axes[idx].grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width() / 2., height,
                           f'{value:.3f}', ha='center', va='bottom',
                           fontweight='bold', fontsize=10)

    plt.tight_layout()
    plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
    print(" Saved: metrics_comparison.png")
    plt.close()


def create_summary_table(results):

    print("\n" + "=" * 80)
    print("CREATING SUMMARY TABLE")
    print("=" * 80)

    summary_data = []

    for model_name, metrics in results.items():
        row = {
            'Model': model_name,
            'Accuracy': f"{metrics['Accuracy']:.4f}",
            'Precision': f"{metrics['Precision']:.4f}",
            'Recall (TPR)': f"{metrics['Recall (TPR)']:.4f}",
            'F1-Score': f"{metrics['F1-Score']:.4f}",
            'Specificity': f"{metrics['Specificity (TNR)']:.4f}",
            'FPR': f"{metrics['False Positive Rate']:.4f}",
            'PPV': f"{metrics['Positive Predictive Value']:.4f}",
            'NPV': f"{metrics['Negative Predictive Value']:.4f}",
            'Training Time (s)': f"{metrics['Training Time']:.2f}",
            'Memory (MB)': f"{metrics['Memory Used']:.2f}"
        }

        if 'ROC-AUC' in metrics:
            row['ROC-AUC'] = f"{metrics['ROC-AUC']:.4f}"
        else:
            row['ROC-AUC'] = 'N/A'

        summary_data.append(row)

    summary_df = pd.DataFrame(summary_data)

    try:
        summary_df.to_csv('model_comparison_summary.csv', index=False)
        print(" Saved: model_comparison_summary.csv")
    except PermissionError:
        print(" Warning: Could not save CSV (file may be open in Excel)")
        print("  Trying alternative filename...")
        import time
        alt_filename = f'model_comparison_summary_{int(time.time())}.csv'
        summary_df.to_csv(alt_filename, index=False)
        print(f" Saved: {alt_filename}")

    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(summary_df.to_string(index=False))

    return summary_df

def generate_detailed_reports(X_test, y_test, models):

    print("\n" + "=" * 80)
    print("GENERATING DETAILED CLASSIFICATION REPORTS")
    print("=" * 80)

    with open('detailed_classification_reports.txt', 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("DETAILED CLASSIFICATION REPORTS\n")
        f.write("=" * 80 + "\n\n")

        for model_name, model_info in models.items():
            model = model_info['model']
            y_pred = model.predict(X_test)

            f.write("\n" + "=" * 80 + "\n")
            f.write(f"{model_name}\n")
            f.write("=" * 80 + "\n")
            f.write(f"\nBest Hyperparameters:\n{model_info['best_params']}\n\n")
            f.write("Classification Report:\n")
            f.write(classification_report(y_test, y_pred,
                                          target_names=['No Disease', 'Disease']))
            f.write("\n")

    print(" Saved: detailed_classification_reports.txt")

def main():

    print("\n" + "=" * 80)
    print("HEART DISEASE CLASSIFICATION - MODEL EVALUATION")
    print("=" * 80)

    X_test, y_test, models = load_data_and_models()

    results = evaluate_all_models(X_test, y_test, models)

    plot_confusion_matrices(X_test, y_test, models)
    plot_roc_curves(results)
    plot_metrics_comparison(results)

    summary_df = create_summary_table(results)

    generate_detailed_reports(X_test, y_test, models)

    print("\n" + "=" * 80)
    print("MODEL RECOMMENDATION")
    print("=" * 80)

    best_accuracy_model = max(results.items(), key=lambda x: x[1]['Accuracy'])
    print(f"\nBest Model by Accuracy: {best_accuracy_model[0]}")
    print(f"  Accuracy: {best_accuracy_model[1]['Accuracy']:.4f}")

    models_with_auc = {k: v for k, v in results.items() if 'ROC-AUC' in v}
    if models_with_auc:
        best_auc_model = max(models_with_auc.items(), key=lambda x: x[1]['ROC-AUC'])
        print(f"\nBest Model by ROC-AUC: {best_auc_model[0]}")
        print(f"  ROC-AUC: {best_auc_model[1]['ROC-AUC']:.4f}")

    best_f1_model = max(results.items(), key=lambda x: x[1]['F1-Score'])
    print(f"\nBest Model by F1-Score: {best_f1_model[0]}")
    print(f"  F1-Score: {best_f1_model[1]['F1-Score']:.4f}")

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nGenerated Files:")
    print("  1. confusion_matrices.png (5 models)")
    print("  2. roc_curves.png (5 models)")
    print("  3. metrics_comparison.png (5 models)")
    print("  4. model_comparison_summary.csv (5 models)")
    print("  5. detailed_classification_reports.txt (5 models)")
    print("=" * 80)


if __name__ == "__main__":
    main()