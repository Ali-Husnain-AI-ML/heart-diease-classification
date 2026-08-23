import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import pickle
import warnings

warnings.filterwarnings('ignore')

def load_cleaned_data(filepath):

    print("=" * 80)
    print("LOADING CLEANED DATASET")
    print("=" * 80)
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
    return df

def prepare_features_and_target(df):

    print("\n" + "=" * 80)
    print("PREPARING FEATURES AND TARGET")
    print("=" * 80)

    df['target'] = (df['num'] > 0).astype(int)

    X = df.drop(['num', 'target'], axis=1, errors='ignore')
    if 'target_binary' in X.columns:
        X = X.drop('target_binary', axis=1)

    y = df['target']

    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"\nTarget distribution:")
    print(y.value_counts())

    return X, y

def define_column_types(X):

    print("\n" + "=" * 80)
    print("IDENTIFYING COLUMN TYPES")
    print("=" * 80)

    numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

    categorical_features_onehot = ['cp', 'restecg', 'slope', 'thal']

    binary_features = ['sex', 'fbs', 'exang', 'ca']

    print(f"\nNumerical features ({len(numerical_features)}): {numerical_features}")
    print(
        f"Categorical features for one-hot encoding ({len(categorical_features_onehot)}): {categorical_features_onehot}")
    print(f"Binary features ({len(binary_features)}): {binary_features}")

    return numerical_features, categorical_features_onehot, binary_features


def create_preprocessor(numerical_features, categorical_features):

    print("\n" + "=" * 80)
    print("CREATING PREPROCESSING PIPELINE")
    print("=" * 80)

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
        ],
        remainder='passthrough'  # Keep binary features as is
    )

    print(" Preprocessing pipeline created:")
    print("  - StandardScaler for numerical features")
    print("  - OneHotEncoder for categorical features")
    print("  - Binary features passed through unchanged")

    return preprocessor


def split_and_preprocess(X, y, test_size=0.2, random_state=42):

    print("\n" + "=" * 80)
    print("SPLITTING AND PREPROCESSING DATA")
    print("=" * 80)

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')

    X = X.fillna(X.median())

    numerical_features, categorical_features, binary_features = define_column_types(X)

    all_required = numerical_features + categorical_features + binary_features
    missing_cols = [col for col in all_required if col not in X.columns]
    if missing_cols:
        print(f" Warning: Missing columns: {missing_cols}")

        numerical_features = [col for col in numerical_features if col in X.columns]
        categorical_features = [col for col in categorical_features if col in X.columns]
        binary_features = [col for col in binary_features if col in X.columns]

    print(f"\nPerforming {int((1 - test_size) * 100)}/{int(test_size * 100)} train-test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Test set size: {X_test.shape[0]} samples")

    preprocessor = create_preprocessor(numerical_features, categorical_features)

    print("\n" + "=" * 80)
    print("FITTING PREPROCESSOR ON TRAINING DATA")
    print("=" * 80)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print(f"\nProcessed training set shape: {X_train_processed.shape}")
    print(f"Processed test set shape: {X_test_processed.shape}")

    feature_names = []

    feature_names.extend(numerical_features)

    if categorical_features:
        cat_encoder = preprocessor.named_transformers_['cat']
        cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
        feature_names.extend(cat_feature_names)

    feature_names.extend(binary_features)

    print(f"\nTotal features after preprocessing: {len(feature_names)}")

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor, feature_names

def save_preprocessed_data(X_train, X_test, y_train, y_test, preprocessor, feature_names):

    print("\n" + "=" * 80)
    print("SAVING PREPROCESSED DATA")
    print("=" * 80)

    np.save('X_train.npy', X_train)
    np.save('X_test.npy', X_test)
    np.save('y_train.npy', y_train)
    np.save('y_test.npy', y_test)

    with open('preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)

    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(feature_names, f)

    print(" Saved:")
    print("  - X_train.npy")
    print("  - X_test.npy")
    print("  - y_train.npy")
    print("  - y_test.npy")
    print("  - preprocessor.pkl")
    print("  - feature_names.pkl")


def main():

    print("\n" + "=" * 80)
    print("HEART DISEASE CLASSIFICATION - DATA PREPROCESSING")
    print("=" * 80)

    df = load_cleaned_data('cleaned_data.csv')

    X, y = prepare_features_and_target(df)

    X_train, X_test, y_train, y_test, preprocessor, feature_names = split_and_preprocess(
        X, y, test_size=0.2, random_state=42
    )

    save_preprocessed_data(X_train, X_test, y_train, y_test, preprocessor, feature_names)

    print("\n" + "=" * 80)
    print("PREPROCESSING SUMMARY")
    print("=" * 80)
    print(f"Original features: {X.shape[1]}")
    print(f"Features after preprocessing: {X_train.shape[1]}")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Target classes: {len(np.unique(y))}")

    print("\n" + "=" * 80)
    print("PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()