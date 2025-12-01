import os
import pandas as pd
from sklearn.model_selection import train_test_split
import string

# load raw data
RAW_DATA_PATH = "data/raw/news_raw.csv"
PROCESSED_DIR = "data/processed"
TRAIN_FILE = os.path.join(PROCESSED_DIR, "train.csv")
DEV_FILE = os.path.join(PROCESSED_DIR, "dev.csv")
TEST_FILE = os.path.join(PROCESSED_DIR, "test.csv")
TEST_SIZE = 0.2
DEV_SIZE = 0.1  # fraction of remaining after train split

# clean text
def clean_text(text):
    """
    Lowercase, strip whitespace, remove punctuation
    """
    text = str(text).lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def main():
    # Create processed directory if it doesn't exist
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # Load raw CSV
    df = pd.read_csv(RAW_DATA_PATH)

    # Check if the expected columns exist
    expected_columns = ['Title', 'Category']
    for col in expected_columns:
        if col not in df.columns:
            raise ValueError(f"Expected column '{col}' in CSV")

    # Clean text column
    df['headline'] = df['Title'].apply(clean_text)

    # Use Category column as label
    df['category'] = df['Category']

    # Keep only the two needed columns
    df = df[['headline', 'category']]

    # Split data
    train_df, temp_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=42, stratify=df['category']
    )
    dev_size_adjusted = DEV_SIZE / TEST_SIZE  # adjust dev fraction
    dev_df, test_df = train_test_split(
        temp_df, test_size=1-dev_size_adjusted, random_state=42, stratify=temp_df['category']
    )

    # Save processed files
    train_df.to_csv(TRAIN_FILE, index=False)
    dev_df.to_csv(DEV_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    print(f"Saved train/dev/test splits to {PROCESSED_DIR}")

if __name__ == "__main__":
    main()
