import os
import argparse
from collections import Counter

import pandas as pd
from sklearn.metrics import classification_report


def load_data():
    """Load train + dev + test from data/processed."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, '..', 'data', 'processed')

    train_path = os.path.join(data_dir, 'train.csv')
    dev_path = os.path.join(data_dir, 'dev.csv')
    test_path = os.path.join(data_dir, 'test.csv')

    try:
        train_df = pd.read_csv(train_path)
        dev_df = pd.read_csv(dev_path)
        test_df = pd.read_csv(test_path)
    except FileNotFoundError:
        print(f"ERROR: Could not find files in {data_dir}")
        raise

    # enforce expected columns
    for df_name, df in [("train", train_df), ("dev", dev_df), ("test", test_df)]:
        if not {"headline", "category"}.issubset(df.columns):
            raise ValueError(
                f"{df_name}.csv must contain 'headline' and 'category' columns, "
                f"but has: {list(df.columns)}"
            )

    return train_df, dev_df, test_df


def keyword_classifier(text, majority_label: str) -> str:
    t = str(text).lower()

    # 1. Politics
    if any(x in t for x in ['election', 'senate', 'president', 'biden', 'trump',
                            'law', 'court', 'congress', 'policy']):
        return 'politics'

    # 2. Business
    if any(x in t for x in ['stock', 'market', 'economy', 'ceo', 'inflation',
                            'price', 'bank', 'trade', 'money']):
        return 'business'

    # 3. Sports
    if any(x in t for x in ['game', 'score', 'team', 'cup', 'nba', 'nfl',
                            'olympic', 'champion', 'league', 'match']):
        return 'sports'

    # 4. Technology  (use 'tech' to match your labels)
    if any(x in t for x in ['google', 'apple', 'microsoft', 'ai', 'software',
                            'app', 'crypto', 'robot', 'cyber', 'tech']):
        return 'tech'

    # 5. Entertainment
    if any(x in t for x in ['movie', 'star', 'film', 'music', 'celebrity',
                            'actor', 'concert', 'hollywood', 'series']):
        return 'entertainment'

    # 6. Health
    if any(x in t for x in ['virus', 'hospital', 'doctor', 'cancer', 'study',
                            'covid', 'health', 'disease', 'patient']):
        return 'health'

    # fallback: majority label
    return majority_label


def run_baselines(eval_split: str):
    print("--- 1. LOADING DATA ---")
    train_df, dev_df, test_df = load_data()
    print("Loaded train/dev/test with columns:", list(train_df.columns))

    text_col = 'headline'
    target_col = 'category'

    # choose which split to evaluate on
    if eval_split == "dev":
        eval_df = dev_df
    elif eval_split == "test":
        eval_df = test_df
    else:
        raise ValueError("eval_split must be 'dev' or 'test'")

    print(f"\nEvaluating baselines on: {eval_split.upper()} set "
          f"({len(eval_df)} examples)")


    print("\n--- 2. MAJORITY BASELINE ---")

    majority_label = train_df[target_col].value_counts().idxmax()
    print(f"Most common label in TRAIN: {majority_label}")

    majority_preds = [majority_label] * len(eval_df)

    print("\n[Majority Baseline Results]")
    print(classification_report(
        eval_df[target_col],
        majority_preds,
        zero_division=0
    ))


    print("\n--- 3. KEYWORD BASELINE ---")

    keyword_preds = eval_df[text_col].apply(
        lambda x: keyword_classifier(x, majority_label)
    )

    print("\n[Keyword Baseline Results]")
    print(classification_report(
        eval_df[target_col],
        keyword_preds,
        zero_division=0
    ))
    # save predictions if evaluated
    return eval_df, majority_preds, keyword_preds


def main():
    parser = argparse.ArgumentParser(
        description="Run baselines on dev or test split."
    )
    
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        required=True,
        help="Which split to evaluate on."
    )
    parser.add_argument(
        
        # save predictions to memory
        "--save-preds",
        action="store_true",
        help="Save keyword baseline predictions."
    )
    
    args = parser.parse_args()

    # run_baselines(args.split)

    eval_df, majority_preds, keyword_preds = run_baselines(args.split)

    if args.save_preds:
        import os
        import pandas as pd
        os.makedirs("predictions", exist_ok=True)
        out_path = "predictions/baseline_predictions.csv"

        pd.DataFrame({
            "pred": keyword_preds
        }).to_csv(out_path, index=False)

        print(f"\nSaved baseline predictions to {out_path}")

if __name__ == "__main__":
    main()
