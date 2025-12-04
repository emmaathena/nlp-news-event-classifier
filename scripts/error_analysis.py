import pandas as pd

def show_errors(gold_path, pred_path, n=20):
    gold = pd.read_csv(gold_path)
    pred = pd.read_csv(pred_path)

    df = gold.copy()
    df['prediction'] = pred['pred']

    errors = df[df['prediction'] != df['category']]

    print(errors.head(n))
    print("\nTotal errors:", len(errors))

if __name__ == "__main__":
    # Paths to your gold labels and predictions
    gold_path = "data/processed/test.csv"
    pred_path = "predictions/baseline_predictions.csv"

    show_errors(gold_path, pred_path, n=20)
