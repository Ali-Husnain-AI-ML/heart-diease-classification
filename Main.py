import os
import sys
import subprocess
import time

def print_header(text):

    print("\n" + "=" * 80)
    print(f" {text}")
    print("=" * 80 + "\n")


def run_script(script_name, description):

    print_header(f"STEP: {description}")
    print(f"Running: {script_name}")
    print("-" * 80)

    start_time = time.time()

    try:
        subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )

        elapsed_time = time.time() - start_time
        print("-" * 80)
        print(f" {description} completed successfully in {elapsed_time:.2f} seconds")
        return True

    except subprocess.CalledProcessError as e:
        elapsed_time = time.time() - start_time
        print("-" * 80)
        print(f" Error in {description} after {elapsed_time:.2f} seconds")
        print(f"Error: {e}")
        return False

    except FileNotFoundError:
        print(f" Error: {script_name} not found")
        return False


def check_data_file():

    if not os.path.exists('processed_cleveland.csv'):
        print("\n" + "=" * 80)
        print("ERROR: Dataset file 'processed_cleveland.csv' not found!")
        print("=" * 80)
        print("\nPlease ensure the dataset file is in the same directory as this script.")
        return False
    return True


def main():

    print("\n" + "=" * 100)
    print(" " * 20 + "HEART DISEASE CLASSIFICATION PROJECT")
    print(" " * 25 + "Complete ML Pipeline Execution")
    print("=" * 100)

    if not check_data_file():
        return

    total_start_time = time.time()

    steps = [
        ("EDA.py", "Exploratory Data Analysis"),
        ("DataPreprocessing.py", "Data Preprocessing"),
        ("Models.py", "Model Training"),
        ("Evaluation.py", "Model Evaluation"),
        ("PCA_Analysis.py", "PCA Analysis"),
    ]

    results = {}

    for script, description in steps:
        success = run_script(script, description)
        results[description] = success

        if not success:
            print_header("PIPELINE EXECUTION FAILED")
            print(f"Failed at: {description}")
            print("Please check the error messages above and fix the issues.")
            return

        time.sleep(1)

    total_time = time.time() - total_start_time

    print("\n" + "=" * 100)
    print(" " * 35 + "EXECUTION SUMMARY")
    print("=" * 100)

    print("\nCompleted Steps:")
    for step, success in results.items():
        status = " SUCCESS" if success else " FAILED"
        print(f"  {step:.<50} {status}")

    print(f"\nTotal Execution Time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)")

    print("\n" + "=" * 100)
    print(" " * 30 + "ALL TASKS COMPLETED SUCCESSFULLY!")
    print("=" * 100)

    print("\nGenerated Files:")
    print("  Data Files:")
    print("     cleaned_data.csv")
    print("     X_train.npy, X_test.npy, y_train.npy, y_test.npy")
    print("     preprocessor.pkl, feature_names.pkl")

    print("\n  Model Files:")
    print("     model_logistic_regression.pkl")
    print("     model_knn.pkl")
    print("     model_svm.pkl")
    print("     model_random_forest.pkl")
    print("     model_ann.pkl")

    print("\n  Visualization Files:")
    print("     correlation_heatmap.png")
    print("     target_distribution.png")
    print("     age_distribution.png")
    print("     cholesterol_distribution.png")
    print("     confusion_matrices.png")
    print("     roc_curves.png")
    print("     metrics_comparison.png")

    print("\n  Report Files:")
    print("     model_comparison_summary.csv")
    print("     detailed_classification_reports.txt")

    print("\n  PCA Files:")
    print("     pca_analysis.png")
    print("     pca_comparison.png")
    print("     pca_model.pkl")
    print("     pca_analysis_report.txt")

    print("\n" + "=" * 100)
    print("\nWe now can use these results to create our project report!")
    print("=" * 100 + "\n")


if __name__ == "__main__":
    main()
