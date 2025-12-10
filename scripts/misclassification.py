import sys
import pandas as pd

def show_errors(gold_path, pred_path, n=20):
    gold = pd.read_csv(gold_path)
    pred = pd.read_csv(pred_path)

    df = gold.copy()
    df["prediction"] = pred["pred"]

    errors = df[df["prediction"] != df["category"]]

    print("\n--- SAMPLE MISCLASSIFICATIONS ---\n")
    
    for _, row in errors.head(n).iterrows():
        print(f"Headline: {row['headline']}")
        print(f"Gold: {row['category']}  |  Predicted: {row['prediction']}")
        print("-" * 60)

    print(f"\nTotal errors: {len(errors)}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python scripts/error_analysis.py <gold_file.csv> <pred_file.csv>")
        sys.exit(1)

    show_errors(sys.argv[1], sys.argv[2])
