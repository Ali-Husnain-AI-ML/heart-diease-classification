# ❤️ Heart Disease Classification & Comparison

A comprehensive Machine Learning project that predicts the presence of heart disease using multiple supervised learning algorithms. The project follows a complete end-to-end ML pipeline including data preprocessing, exploratory data analysis (EDA), feature engineering, dimensionality reduction using PCA, model training, hyperparameter tuning, and performance comparison.

---

# 📌 Project Overview

Cardiovascular disease is one of the leading causes of death worldwide. Early prediction can significantly improve diagnosis and treatment outcomes.

This project compares multiple Machine Learning algorithms on the Cleveland Clinic Heart Disease Dataset to identify the most effective model for binary heart disease classification. Additionally, Principal Component Analysis (PCA) is applied to evaluate the impact of dimensionality reduction on model accuracy and computational efficiency. :contentReference[oaicite:0]{index=0}

---

# ✨ Features

- 📊 Exploratory Data Analysis (EDA)
- 🧹 Data Cleaning & Missing Value Handling
- 🔄 Feature Scaling & One-Hot Encoding
- 📉 Principal Component Analysis (PCA)
- 🤖 Multiple Machine Learning Models
- ⚙️ Hyperparameter Optimization using GridSearchCV
- 📈 Model Performance Comparison
- 📋 Confusion Matrix & ROC Curves
- 📊 Accuracy, Precision, Recall, F1-Score & ROC-AUC Evaluation

---

# 🛠️ Technology Stack

| Component | Technology |
|-----------|------------|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Hyperparameter Tuning | GridSearchCV |
| Dimensionality Reduction | PCA |
| Development Environment | VS Code / Pycharm |

---

# 🤖 Machine Learning Algorithms

The following classification algorithms were implemented and compared:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Random Forest
- Artificial Neural Network (ANN)

Each model was trained, tuned, and evaluated using the same preprocessing pipeline for fair comparison. 

---

# ⚙️ Machine Learning Pipeline

### 1️⃣ Data Collection

- Cleveland Clinic Heart Disease Dataset

### 2️⃣ Exploratory Data Analysis

- Missing Value Analysis
- Statistical Summary
- Correlation Heatmap
- Histograms
- Target Distribution

### 3️⃣ Data Preprocessing

- Missing Value Handling
- One-Hot Encoding
- Feature Scaling
- Train-Test Split

### 4️⃣ Feature Engineering

- Principal Component Analysis (PCA)
- 95% Variance Retention

### 5️⃣ Model Training

- Logistic Regression
- KNN
- SVM
- Random Forest
- ANN

### 6️⃣ Hyperparameter Tuning

- GridSearchCV

### 7️⃣ Model Evaluation

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- Training Time
- Memory Usage

---

# 📊 Performance Summary

| Model | Accuracy |
|--------|----------|
| Logistic Regression | **88.52%** |
| KNN | **86.89%** |
| SVM | **88.52%** |
| Random Forest | **91.80%** ✅ |
| ANN | **86.89%** |

### 🏆 Best Performing Model

**Random Forest**

- Accuracy: **91.80%**
- ROC-AUC: **0.9697**
- F1-Score: **0.9153**

Random Forest achieved the best overall performance, providing the highest accuracy, ROC-AUC, and F1-score among all evaluated models. :contentReference[oaicite:2]{index=2}

---

# 📂 Project Structure

```text
Heart-Disease-Classification/
│
├── README.md
├── LICENSE
├── ProjectReport.pdf
├── VisualizationFiles/
├── DataPreprocessing.py
├── EDA.py
├── Models.py
├── Evaluation.py
├── PCA_Analysis.py
├── Main.py
├── processed_cleveland.csv
└── .gitignore
```

---

# 📈 Dataset

- **Dataset:** Cleveland Clinic Heart Disease Dataset
- **Source:** UCI Machine Learning Repository (Kaggle Mirror)
- **Records:** 303
- **Features:** 14
- **Task:** Binary Classification

The dataset contains patient clinical attributes used to predict the presence or absence of heart disease. :contentReference[oaicite:3]{index=3}

---

# 📚 Documentation

- 📄 ProjectReport.pdf

---

# 👨‍💻 Author

**Usman Zafar**

BS Computer Science Graduate

---

## ⭐ If you found this project useful, consider giving it a star!