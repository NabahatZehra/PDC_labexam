import pandas as pd
import string
import time
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
import csv

# Download necessary NLTK resources
nltk.download('punkt')
nltk.download('stopwords')

def clean_text(text):
    """Lowercase, remove punctuation, and stopwords."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_words = [w for w in words if w.isalpha() and w not in stop_words]
    return filtered_words

def main():
    start_time = time.time()

    # Load dataset (first 20,000 rows)
    file_path = "reviews.csv"  # make sure this file exists in the same directory
    df = pd.read_csv(file_path, nrows=20000)

    # Identify text column
    if 'review_text' in df.columns:
        text_col = 'review_text'
    elif 'Text' in df.columns:
        text_col = 'Text'
    else:
        raise KeyError("Couldn't find review text column. Expected 'review_text' or 'Text'.")

    all_words = []

    # Clean and process all reviews sequentially
    for review in df[text_col].astype(str):
        all_words.extend(clean_text(review))

    # Count word frequency
    word_counts = Counter(all_words)

    # Top 20 most frequent words
    top_words = word_counts.most_common(20)

    # Write results to CSV
    output_file = "seq_output.csv"
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["word", "frequency"])
        writer.writerows(top_words)

    end_time = time.time()
    elapsed = end_time - start_time

    # Display results
    print(f"Processed 20,000 reviews in {elapsed:.1f} seconds.")
    print("Top words:", ", ".join([f"{w}({c})" for w, c in top_words]))

if __name__ == "__main__":
    main()
