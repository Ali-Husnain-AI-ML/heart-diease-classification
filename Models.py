import numpy as np
import pandas as pd
import pickle
import time
import psutil
import os
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
import warnings

warnings.filterwarnings('ignore')


def load_preprocessed_data():

    print("=" * 80)
    print("LOADING PREPROCESSED DATA")
    print("=" * 80)

    X_train = np.load('X_train.npy')
    X_test = np.load('X_test.npy')
    y_train = np.load('y_train.npy')
    y_test = np.load('y_test.npy')

    print(f" Data loaded successfully!")
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")

    return X_train, X_test, y_train, y_test


def get_memory_usage():

    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


def train_logistic_regression(X_train, y_train):

    print("\n" + "=" * 80)
    print("TRAINING LOGISTIC REGRESSION (BASELINE)")
    print("=" * 80)

    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l2'],
        'solver': ['lbfgs', 'liblinear'],
        'max_iter': [1000]
    }

    mem_before = get_memory_usage()
    start_time = time.time()

    lr = LogisticRegression(random_state=42)
    grid_search = GridSearchCV(lr, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time
    mem_after = get_memory_usage()
    memory_used = mem_after - mem_before

    best_model = grid_search.best_estimator_

    print(f" Training completed in {training_time:.2f} seconds")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    print(f"Memory used: {memory_used:.2f} MB")

    return best_model, training_time, memory_used, grid_search.best_params_

def train_knn(X_train, y_train):

    print("\n" + "=" * 80)
    print("TRAINING K-NEAREST NEIGHBORS (KNN)")
    print("=" * 80)

    param_grid = {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan']
    }

    mem_before = get_memory_usage()
    start_time = time.time()

    knn = KNeighborsClassifier()
    grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time
    mem_after = get_memory_usage()
    memory_used = mem_after - mem_before

    best_model = grid_search.best_estimator_

    print(f" Training completed in {training_time:.2f} seconds")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    print(f"Memory used: {memory_used:.2f} MB")

    return best_model, training_time, memory_used, grid_search.best_params_


def train_svm(X_train, y_train):

    print("\n" + "=" * 80)
    print("TRAINING SUPPORT VECTOR MACHINE (SVM)")
    print("=" * 80)

    param_grid = {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf'],
        'gamma': ['scale', 'auto']
    }

    mem_before = get_memory_usage()
    start_time = time.time()

    svm = SVC(random_state=42, probability=True)
    grid_search = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time
    mem_after = get_memory_usage()
    memory_used = mem_after - mem_before

    best_model = grid_search.best_estimator_

    print(f" Training completed in {training_time:.2f} seconds")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    print(f"Memory used: {memory_used:.2f} MB")

    return best_model, training_time, memory_used, grid_search.best_params_


def train_random_forest(X_train, y_train):

    print("\n" + "=" * 80)
    print("TRAINING RANDOM FOREST")
    print("=" * 80)

    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', 'log2']
    }

    mem_before = get_memory_usage()
    start_time = time.time()

    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time
    mem_after = get_memory_usage()
    memory_used = mem_after - mem_before

    best_model = grid_search.best_estimator_

    print(f" Training completed in {training_time:.2f} seconds")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    print(f"Memory used: {memory_used:.2f} MB")

    return best_model, training_time, memory_used, grid_search.best_params_

def train_ann(X_train, y_train):

    print("\n" + "=" * 80)
    print("TRAINING ARTIFICIAL NEURAL NETWORK (ANN)")
    print("=" * 80)

    param_grid = {
        'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
        'activation': ['relu', 'tanh'],
        'solver': ['adam', 'sgd'],
        'alpha': [0.0001, 0.001, 0.01],
        'learning_rate': ['constant', 'adaptive']
    }

    mem_before = get_memory_usage()
    start_time = time.time()

    ann = MLPClassifier(max_iter=1000, random_state=42, early_stopping=True)
    grid_search = GridSearchCV(ann, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    training_time = time.time() - start_time
    mem_after = get_memory_usage()
    memory_used = mem_after - mem_before

    best_model = grid_search.best_estimator_

    print(f" Training completed in {training_time:.2f} seconds")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV score: {grid_search.best_score_:.4f}")
    print(f"Memory used: {memory_used:.2f} MB")

    return best_model, training_time, memory_used, grid_search.best_params_

def save_models(models_dict):

    print("\n" + "=" * 80)
    print("SAVING TRAINED MODELS")
    print("=" * 80)

    for name, model_info in models_dict.items():
        filename = f"model_{name.lower().replace(' ', '_')}.pkl"
        with open(filename, 'wb') as f:
            pickle.dump(model_info, f)
        print(f" Saved: {filename}")

def main():

    print("\n" + "=" * 80)
    print("HEART DISEASE CLASSIFICATION - MODEL TRAINING")
    print("=" * 80)

    X_train, X_test, y_train, y_test = load_preprocessed_data()

    models = {}

    # 1. Logistic Regression
    lr_model, lr_time, lr_mem, lr_params = train_logistic_regression(X_train, y_train)
    models['Logistic Regression'] = {
        'model': lr_model,
        'training_time': lr_time,
        'memory_used': lr_mem,
        'best_params': lr_params
    }

    # 2. K-Nearest Neighbors
    knn_model, knn_time, knn_mem, knn_params = train_knn(X_train, y_train)
    models['KNN'] = {
        'model': knn_model,
        'training_time': knn_time,
        'memory_used': knn_mem,
        'best_params': knn_params
    }

    # 3. Support Vector Machine
    svm_model, svm_time, svm_mem, svm_params = train_svm(X_train, y_train)
    models['SVM'] = {
        'model': svm_model,
        'training_time': svm_time,
        'memory_used': svm_mem,
        'best_params': svm_params
    }

    # 4. Random Forest
    rf_model, rf_time, rf_mem, rf_params = train_random_forest(X_train, y_train)
    models['Random Forest'] = {
        'model': rf_model,
        'training_time': rf_time,
        'memory_used': rf_mem,
        'best_params': rf_params
    }

    # 5. Artificial Neural Network
    ann_model, ann_time, ann_mem, ann_params = train_ann(X_train, y_train)
    models['ANN'] = {
        'model': ann_model,
        'training_time': ann_time,
        'memory_used': ann_mem,
        'best_params': ann_params
    }

    save_models(models)

    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)

    summary_df = pd.DataFrame({
        'Model': list(models.keys()),
        'Training Time (s)': [models[m]['training_time'] for m in models.keys()],
        'Memory Used (MB)': [models[m]['memory_used'] for m in models.keys()]
    })

    print("\n", summary_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print(f"\nTotal Models Trained: {len(models)}")


if __name__ == "__main__":
    main()