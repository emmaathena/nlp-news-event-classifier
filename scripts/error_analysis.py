import pandas as pd

def show_errors(gold_path, pred_path, n=20):
    gold = pd.read_csv(gold_path)
    pred = pd.read_csv(pred_path)

    df = gold.copy()
    df['prediction'] = pred['prediction']

    errors = df[df['prediction'] != df['category']]

    print(errors.head(n))
    print("\nTotal errors:", len(errors))
