import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import time
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings('ignore')

sns.set_style("whitegrid")

def load_preprocessed_data():

    print("=" * 80)
    print("LOADING PREPROCESSED DATA FOR PCA ANALYSIS")
    print("=" * 80)

    X_train = np.load('X_train.npy')
    X_test = np.load('X_test.npy')
    y_train = np.load('y_train.npy')
    y_test = np.load('y_test.npy')

    print(f" Data loaded successfully!")
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Original number of features: {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test

def perform_pca_analysis(X_train, variance_threshold=0.95):

    print("\n" + "=" * 80)
    print("PERFORMING PCA ANALYSIS")
    print("=" * 80)

    pca_full = PCA()
    pca_full.fit(X_train)

    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

    n_components = np.argmax(cumulative_variance >= variance_threshold) + 1

    print(f"\nVariance threshold: {variance_threshold * 100}%")
    print(f"Number of components needed: {n_components}")
    print(f"Actual variance explained: {cumulative_variance[n_components - 1] * 100:.2f}%")
    print(f"Features reduced from {X_train.shape[1]} to {n_components}")

    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X_train)

    return pca, n_components, pca_full.explained_variance_ratio_

def visualize_pca_analysis(explained_variance_ratio, n_components_95):

    print("\n" + "=" * 80)
    print("CREATING PCA VISUALIZATIONS")
    print("=" * 80)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].bar(range(1, len(explained_variance_ratio) + 1),
                explained_variance_ratio,
                color='skyblue', edgecolor='black', alpha=0.8)
    axes[0].set_xlabel('Principal Component', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Explained Variance Ratio', fontsize=12, fontweight='bold')
    axes[0].set_title('Explained Variance by Component', fontsize=14, fontweight='bold')
    axes[0].axvline(x=n_components_95, color='red', linestyle='--',
                    linewidth=2, label=f'{n_components_95} components (95% variance)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    cumulative_variance = np.cumsum(explained_variance_ratio)
    axes[1].plot(range(1, len(cumulative_variance) + 1),
                 cumulative_variance,
                 marker='o', linewidth=2.5, markersize=6, color='#2ecc71')
    axes[1].axhline(y=0.95, color='red', linestyle='--',
                    linewidth=2, label='95% threshold')
    axes[1].axvline(x=n_components_95, color='red', linestyle='--',
                    linewidth=2, alpha=0.5)
    axes[1].set_xlabel('Number of Components', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Cumulative Explained Variance', fontsize=12, fontweight='bold')
    axes[1].set_title('Cumulative Explained Variance', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig('pca_analysis.png', dpi=300, bbox_inches='tight')
    print(" Saved: pca_analysis.png")
    plt.close()

def train_models_with_pca(X_train_pca, X_test_pca, y_train, y_test):

    print("\n" + "=" * 80)
    print("TRAINING ALL 5 MODELS WITH PCA FEATURES")
    print("=" * 80)

    results = {}

    # 1. Logistic Regression with PCA
    print("\n1. Training Logistic Regression with PCA...")
    start_time = time.time()
    lr_pca = LogisticRegression(max_iter=1000, random_state=42)
    lr_pca.fit(X_train_pca, y_train)
    training_time = time.time() - start_time
    y_pred_lr = lr_pca.predict(X_test_pca)

    results['Logistic Regression (PCA)'] = {
        'model': lr_pca,
        'accuracy': accuracy_score(y_test, y_pred_lr),
        'predictions': y_pred_lr,
        'training_time': training_time
    }
    print(f"   Accuracy: {results['Logistic Regression (PCA)']['accuracy']:.4f}")
    print(f"   Training Time: {training_time:.2f} seconds")

    # 2. KNN with PCA
    print("\n2. Training KNN with PCA...")
    start_time = time.time()
    knn_pca = KNeighborsClassifier(n_neighbors=5)
    knn_pca.fit(X_train_pca, y_train)
    training_time = time.time() - start_time
    y_pred_knn = knn_pca.predict(X_test_pca)

    results['KNN (PCA)'] = {
        'model': knn_pca,
        'accuracy': accuracy_score(y_test, y_pred_knn),
        'predictions': y_pred_knn,
        'training_time': training_time
    }
    print(f"   Accuracy: {results['KNN (PCA)']['accuracy']:.4f}")
    print(f"   Training Time: {training_time:.2f} seconds")

    # 3. SVM with PCA
    print("\n3. Training SVM with PCA...")
    start_time = time.time()
    svm_pca = SVC(kernel='rbf', random_state=42)
    svm_pca.fit(X_train_pca, y_train)
    training_time = time.time() - start_time
    y_pred_svm = svm_pca.predict(X_test_pca)

    results['SVM (PCA)'] = {
        'model': svm_pca,
        'accuracy': accuracy_score(y_test, y_pred_svm),
        'predictions': y_pred_svm,
        'training_time': training_time
    }
    print(f"   Accuracy: {results['SVM (PCA)']['accuracy']:.4f}")
    print(f"   Training Time: {training_time:.2f} seconds")

    # 4. Random Forest with PCA
    print("\n4. Training Random Forest with PCA...")
    start_time = time.time()
    rf_pca = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_pca.fit(X_train_pca, y_train)
    training_time = time.time() - start_time
    y_pred_rf = rf_pca.predict(X_test_pca)

    results['Random Forest (PCA)'] = {
        'model': rf_pca,
        'accuracy': accuracy_score(y_test, y_pred_rf),
        'predictions': y_pred_rf,
        'training_time': training_time
    }
    print(f"   Accuracy: {results['Random Forest (PCA)']['accuracy']:.4f}")
    print(f"   Training Time: {training_time:.2f} seconds")

    # 5. ANN with PCA
    print("\n5. Training ANN with PCA...")
    start_time = time.time()
    ann_pca = MLPClassifier(hidden_layer_sizes=(50, 50), max_iter=1000,
                           random_state=42, early_stopping=True)
    ann_pca.fit(X_train_pca, y_train)
    training_time = time.time() - start_time
    y_pred_ann = ann_pca.predict(X_test_pca)

    results['ANN (PCA)'] = {
        'model': ann_pca,
        'accuracy': accuracy_score(y_test, y_pred_ann),
        'predictions': y_pred_ann,
        'training_time': training_time
    }
    print(f"   Accuracy: {results['ANN (PCA)']['accuracy']:.4f}")
    print(f"   Training Time: {training_time:.2f} seconds")

    print(f"\n All 5 models trained with PCA successfully!")

    return results


def compare_with_without_pca(results_pca):

    print("\n" + "=" * 80)
    print("COMPARING ALL 5 MODELS: WITH vs WITHOUT PCA")
    print("=" * 80)

    try:
        summary_df = pd.read_csv('model_comparison_summary.csv')

        print("\n" + "="*80)
        print("DETAILED COMPARISON TABLE - ALL 5 MODELS")
        print("="*80)

        comparison_data = []

        models_map = {
            'Logistic Regression (PCA)': 'Logistic Regression',
            'KNN (PCA)': 'KNN',
            'SVM (PCA)': 'SVM',
            'Random Forest (PCA)': 'Random Forest',
            'ANN (PCA)': 'ANN'
        }

        for pca_model, orig_model in models_map.items():

            orig_row = summary_df[summary_df['Model'] == orig_model]
            if not orig_row.empty:
                orig_acc = float(orig_row['Accuracy'].values[0])
                orig_time = float(orig_row['Training Time (s)'].values[0])
            else:
                orig_acc = 0
                orig_time = 0

            pca_acc = results_pca[pca_model]['accuracy']
            pca_time = results_pca[pca_model]['training_time']

            comparison_data.append({
                'Model': orig_model,
                'Without PCA - Accuracy': f"{orig_acc:.4f}",
                'Without PCA - Time (s)': f"{orig_time:.2f}",
                'With PCA - Accuracy': f"{pca_acc:.4f}",
                'With PCA - Time (s)': f"{pca_time:.2f}",
                'Accuracy Difference': f"{(pca_acc - orig_acc):.4f}",
                'Time Difference (s)': f"{(pca_time - orig_time):.2f}"
            })

        comparison_df = pd.DataFrame(comparison_data)
        print("\n", comparison_df.to_string(index=False))

        comparison_df.to_csv('pca_comparison_table.csv', index=False)
        print("\n Saved: pca_comparison_table.csv")

        fig, axes = plt.subplots(1, 2, figsize=(18, 7))

        models = list(models_map.values())
        x_pos = np.arange(len(models))
        width = 0.35

        accuracies_without_pca = []
        accuracies_with_pca = []
        times_without_pca = []
        times_with_pca = []

        for pca_model, orig_model in models_map.items():
            orig_row = summary_df[summary_df['Model'] == orig_model]
            if not orig_row.empty:
                accuracies_without_pca.append(float(orig_row['Accuracy'].values[0]))
                times_without_pca.append(float(orig_row['Training Time (s)'].values[0]))
            else:
                accuracies_without_pca.append(0)
                times_without_pca.append(0)

            accuracies_with_pca.append(results_pca[pca_model]['accuracy'])
            times_with_pca.append(results_pca[pca_model]['training_time'])

        bars1 = axes[0].bar(x_pos - width/2, accuracies_without_pca, width,
                           label='Without PCA', color='#3498db', edgecolor='black', alpha=0.8)
        bars2 = axes[0].bar(x_pos + width/2, accuracies_with_pca, width,
                           label='With PCA', color='#e74c3c', edgecolor='black', alpha=0.8)

        axes[0].set_xlabel('Models', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        axes[0].set_title('Accuracy Comparison: With vs Without PCA (All 5 Models)', 
                         fontsize=13, fontweight='bold')
        axes[0].set_xticks(x_pos)
        axes[0].set_xticklabels(models, rotation=45, ha='right', fontsize=10)
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3, axis='y')
        axes[0].set_ylim([0, 1.1])

        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                axes[0].text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.3f}', ha='center', va='bottom', 
                           fontweight='bold', fontsize=9)

        bars3 = axes[1].bar(x_pos - width/2, times_without_pca, width,
                           label='Without PCA', color='#2ecc71', edgecolor='black', alpha=0.8)
        bars4 = axes[1].bar(x_pos + width/2, times_with_pca, width,
                           label='With PCA', color='#f39c12', edgecolor='black', alpha=0.8)

        axes[1].set_xlabel('Models', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Training Time (seconds)', fontsize=12, fontweight='bold')
        axes[1].set_title('Training Time Comparison: With vs Without PCA (All 5 Models)', 
                         fontsize=13, fontweight='bold')
        axes[1].set_xticks(x_pos)
        axes[1].set_xticklabels(models, rotation=45, ha='right', fontsize=10)
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3, axis='y')

        for bars in [bars3, bars4]:
            for bar in bars:
                height = bar.get_height()
                axes[1].text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.2f}s', ha='center', va='bottom', 
                           fontweight='bold', fontsize=9)

        plt.tight_layout()
        plt.savefig('pca_comparison.png', dpi=300, bbox_inches='tight')
        print(" Saved: pca_comparison.png (2 charts: Accuracy + Time)")
        plt.close()

    except FileNotFoundError:
        print("\n Warning: model_comparison_summary.csv not found")
        print("Run Evaluation.py first to generate comparison data")

def save_pca_results(pca, results_pca, n_components):

    print("\n" + "=" * 80)
    print("SAVING PCA RESULTS")
    print("=" * 80)

    with open('pca_model.pkl', 'wb') as f:
        pickle.dump(pca, f)
    print(" Saved: pca_model.pkl")

    for model_name, result in results_pca.items():
        filename = f"model_{model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.pkl"
        with open(filename, 'wb') as f:
            pickle.dump(result['model'], f)
        print(f" Saved: {filename}")

    with open('pca_analysis_report.txt', 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("PCA ANALYSIS REPORT - ALL 5 MODELS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Number of components (95% variance): {n_components}\n")
        f.write(f"Variance explained: {pca.explained_variance_ratio_.sum() * 100:.2f}%\n\n")
        f.write("Component-wise Explained Variance:\n")
        for i, var in enumerate(pca.explained_variance_ratio_, 1):
            f.write(f"  PC{i}: {var * 100:.2f}%\n")
        f.write("\n" + "=" * 80 + "\n")
        f.write("MODEL RESULTS WITH PCA (ALL 5 MODELS)\n")
        f.write("=" * 80 + "\n\n")
        for model_name, result in results_pca.items():
            f.write(f"{model_name}:\n")
            f.write(f"  Accuracy: {result['accuracy']:.4f}\n")
            f.write(f"  Training Time: {result['training_time']:.2f} seconds\n\n")

    print(" Saved: pca_analysis_report.txt")

def main():

    print("\n" + "=" * 80)
    print("HEART DISEASE CLASSIFICATION - PCA ANALYSIS (ALL 5 MODELS)")
    print("=" * 80)

    X_train, X_test, y_train, y_test = load_preprocessed_data()

    pca, n_components, explained_variance_ratio = perform_pca_analysis(X_train, variance_threshold=0.95)

    visualize_pca_analysis(explained_variance_ratio, n_components)

    print("\n" + "=" * 80)
    print("TRANSFORMING DATA WITH PCA")
    print("=" * 80)
    X_train_pca = pca.transform(X_train)
    X_test_pca = pca.transform(X_test)
    print(f" Data transformed successfully!")
    print(f"New feature dimensions: {X_train_pca.shape[1]}")

    results_pca = train_models_with_pca(X_train_pca, X_test_pca, y_train, y_test)

    compare_with_without_pca(results_pca)

    save_pca_results(pca, results_pca, n_components)

    print("\n" + "=" * 80)
    print("PCA ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nGenerated Files:")
    print("  1. pca_analysis.png - Variance explanation visualization")
    print("  2. pca_comparison.png - Accuracy & Time comparison (2 charts, 5 models)")
    print("  3. pca_comparison_table.csv - Detailed comparison table (5 models)")
    print("  4. pca_model.pkl - Fitted PCA model")
    print("  5. pca_analysis_report.txt - Complete analysis report (5 models)")
    print("  6. PCA-trained model files (.pkl) - All 5 models")
    print("=" * 80)
    print("\n ALL 5 MODELS trained and compared with PCA successfully!")


if __name__ == "__main__":
    main()