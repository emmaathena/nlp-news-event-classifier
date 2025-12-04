import sys
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

def main():
    if len(sys.argv) != 3:
        print("Usage: python scripts/evaluate.py <gold_file.csv> <pred_file.csv>")
        sys.exit(1)

    gold_path = sys.argv[1]
    pred_path = sys.argv[2]

    print(f"Loading gold labels from: {gold_path}")
    print(f"Loading predictions from: {pred_path}")

    gold_df = pd.read_csv(gold_path)
    pred_df = pd.read_csv(pred_path)

    # Expected columns
    if "category" not in gold_df.columns:
        raise ValueError("Gold file must contain column: 'category'")
    if "pred" not in pred_df.columns:
        raise ValueError("Pred file must contain column: 'pred'")

    y_true = gold_df["category"]
    y_pred = pred_df["pred"]

    print("\n--- EVALUATION RESULTS ---\n")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}\n")

    print(classification_report(y_true, y_pred))

if __name__ == "__main__":
    main()
