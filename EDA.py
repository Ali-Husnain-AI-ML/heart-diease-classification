import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def load_data(filepath):

    print("=" * 80)
    print("LOADING DATASET")
    print("=" * 80)
    df = pd.read_csv(filepath)
    print(f"Dataset loaded successfully!")
    print(f"Shape: {df.shape}")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    return df

def check_missing_values(df):

    print("\n" + "=" * 80)
    print("MISSING VALUE ANALYSIS")
    print("=" * 80)

    df_clean = df.replace('?', np.nan)

    missing_stats = pd.DataFrame({
        'Missing_Count': df_clean.isnull().sum(),
        'Missing_Percentage': (df_clean.isnull().sum() / len(df_clean)) * 100
    })

    print("\nMissing Values Summary:")
    print(missing_stats[missing_stats['Missing_Count'] > 0])

    if missing_stats['Missing_Count'].sum() == 0:
        print("\nNo missing values found in the dataset!")
    else:
        print(f"\nTotal missing values: {missing_stats['Missing_Count'].sum()}")

        for col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0:
                if df_clean[col].dtype in ['float64', 'int64']:
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
                else:
                    df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)

        print("\nMissing values handled successfully!")

    return df_clean

def statistical_summary(df):

    print("\n" + "=" * 80)
    print("STATISTICAL SUMMARY")
    print("=" * 80)

    numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    stats_df = pd.DataFrame({
        'Feature': numeric_cols,
        'Mean': [df[col].mean() for col in numeric_cols],
        'Median': [df[col].median() for col in numeric_cols],
        'Std_Dev': [df[col].std() for col in numeric_cols],
        'Min': [df[col].min() for col in numeric_cols],
        'Max': [df[col].max() for col in numeric_cols]
    })

    print("\nNumerical Features Statistics:")
    print(stats_df.to_string(index=False))

    return stats_df

def visualize_data(df):

    print("\n" + "=" * 80)
    print("CREATING VISUALIZATIONS")
    print("=" * 80)

    for col in ['ca', 'thal']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    print("\n1. Generating Correlation Heatmap...")
    plt.figure(figsize=(14, 10))

    numeric_df = df.select_dtypes(include=[np.number])
    correlation_matrix = numeric_df.corr()

    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Heatmap of Features', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("   Saved: correlation_heatmap.png")
    plt.close()

    print("\n2. Generating Target Variable Distribution...")
    plt.figure(figsize=(10, 6))

    df['target_binary'] = (df['num'] > 0).astype(int)

    target_counts = df['target_binary'].value_counts()
    colors = ['#2ecc71', '#e74c3c']

    plt.subplot(1, 2, 1)
    plt.bar(target_counts.index, target_counts.values, color=colors, edgecolor='black', linewidth=1.5)
    plt.xlabel('Heart Disease', fontsize=12, fontweight='bold')
    plt.ylabel('Count', fontsize=12, fontweight='bold')
    plt.title('Distribution of Target Variable', fontsize=14, fontweight='bold')
    plt.xticks([0, 1], ['No Disease', 'Disease'])

    for i, v in enumerate(target_counts.values):
        plt.text(i, v + 5, str(v), ha='center', fontweight='bold')

    plt.subplot(1, 2, 2)
    plt.pie(target_counts.values, labels=['No Disease', 'Disease'], autopct='%1.1f%%',
            colors=colors, startangle=90, textprops={'fontsize': 12, 'fontweight': 'bold'})
    plt.title('Target Variable Proportion', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('target_distribution.png', dpi=300, bbox_inches='tight')
    print("   Saved: target_distribution.png")
    plt.close()

    print(f"\n   Class Balance Analysis:")
    print(f"   No Disease (0): {target_counts[0]} ({target_counts[0] / len(df) * 100:.1f}%)")
    print(f"   Disease (1): {target_counts[1]} ({target_counts[1] / len(df) * 100:.1f}%)")

    imbalance_ratio = max(target_counts.values) / min(target_counts.values)
    if imbalance_ratio > 1.5:
        print(f"    Class imbalance detected! Ratio: {imbalance_ratio:.2f}")
    else:
        print(f"    Classes are relatively balanced. Ratio: {imbalance_ratio:.2f}")

    print("\n3. Generating Age Distribution...")
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(df['age'], bins=20, color='skyblue', edgecolor='black', linewidth=1.2)
    plt.xlabel('Age (years)', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title('Age Distribution', fontsize=14, fontweight='bold')
    plt.axvline(df['age'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["age"].mean():.1f}')
    plt.axvline(df['age'].median(), color='green', linestyle='--', linewidth=2,
                label=f'Median: {df["age"].median():.1f}')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.boxplot(df['age'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='lightblue', color='black'),
                medianprops=dict(color='red', linewidth=2))
    plt.ylabel('Age (years)', fontsize=12, fontweight='bold')
    plt.title('Age Box Plot', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('age_distribution.png', dpi=300, bbox_inches='tight')
    print("   Saved: age_distribution.png")
    plt.close()

    print("\n4. Generating Cholesterol Distribution...")
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist(df['chol'], bins=25, color='coral', edgecolor='black', linewidth=1.2)
    plt.xlabel('Cholesterol (mg/dl)', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title('Cholesterol Distribution', fontsize=14, fontweight='bold')
    plt.axvline(df['chol'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["chol"].mean():.1f}')
    plt.axvline(df['chol'].median(), color='green', linestyle='--', linewidth=2,
                label=f'Median: {df["chol"].median():.1f}')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.boxplot(df['chol'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='lightsalmon', color='black'),
                medianprops=dict(color='red', linewidth=2))
    plt.ylabel('Cholesterol (mg/dl)', fontsize=12, fontweight='bold')
    plt.title('Cholesterol Box Plot', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('cholesterol_distribution.png', dpi=300, bbox_inches='tight')
    print("   Saved: cholesterol_distribution.png")
    plt.close()

    print("\n All visualizations created successfully!")


def main():

    print("\n" + "=" * 80)
    print("HEART DISEASE CLASSIFICATION - EXPLORATORY DATA ANALYSIS")
    print("=" * 80)

    df = load_data('processed_cleveland.csv')

    print("\n" + "=" * 80)
    print("DATASET PREVIEW")
    print("=" * 80)
    print("\nFirst 5 rows:")
    print(df.head())

    print("\nData Types:")
    print(df.dtypes)

    df_clean = check_missing_values(df)

    stats = statistical_summary(df_clean)

    visualize_data(df_clean)

    df_clean.to_csv('cleaned_data.csv', index=False)
    print("\n" + "=" * 80)
    print(" Cleaned dataset saved as 'cleaned_data.csv'")
    print("=" * 80)

    print("\n" + "=" * 80)
    print("EDA COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("\nGenerated Files:")
    print("  1. correlation_heatmap.png")
    print("  2. target_distribution.png")
    print("  3. age_distribution.png")
    print("  4. cholesterol_distribution.png")
    print("  5. cleaned_data.csv")
    print("=" * 80)


if __name__ == "__main__":
    main()