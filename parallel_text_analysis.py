import pandas as pd
import string
import time
import warnings
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from multiprocessing import Pool
import nltk

# Suppress nltk download messages
warnings.filterwarnings("ignore")

# --- Setup NLTK resources only once ---
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)

STOP_WORDS = set(stopwords.words('english'))

# --- Text Cleaning ---
def clean_and_tokenize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    words = word_tokenize(text)
    return [w for w in words if w.isalpha() and w not in STOP_WORDS]

# --- Process a chunk of text ---
def process_chunk(text_chunk):
    local_counter = Counter()
    for review in text_chunk:
        local_counter.update(clean_and_tokenize(review))
    return local_counter

# --- Parallel Word Count ---
def parallel_word_count(data, num_workers):
    chunk_size = len(data) // num_workers
    chunks = [data[i:i + chunk_size] for i in range(0, len(data), chunk_size)]

    start = time.time()
    with Pool(processes=num_workers) as pool:
        results = pool.map(process_chunk, chunks)
    end = time.time()

    final_counter = Counter()
    for c in results:
        final_counter.update(c)

    return final_counter, end - start

# --- Main Execution ---
def main():
    df = pd.read_csv("reviews.csv", nrows=20000)

    if 'review_text' in df.columns:
        text_col = 'review_text'
    elif 'Text' in df.columns:
        text_col = 'Text'
    else:
        raise KeyError("Couldn't find review text column. Expected 'review_text' or 'Text'.")

    data = df[text_col].astype(str).tolist()

    workers_list = [1, 2, 4, 8]
    base_time = None
    final_counter = None

    print(f"\n{'='*60}")
    print(f"{'Workers':<10}{'Time (s)':<12}{'Speedup':<12}{'Efficiency (%)':<15}")
    print(f"{'-'*60}")

    for n in workers_list:
        counter, elapsed = parallel_word_count(data, n)

        if base_time is None:
            base_time = elapsed

        speedup = base_time / elapsed
        efficiency = (speedup / n) * 100

        print(f"{n:<10}{elapsed:<12.2f}{speedup:<12.2f}{efficiency:<15.2f}")
        final_counter = counter

    print(f"{'='*60}")
    print("\nTop 20 words saved to 'parallel_output.csv'")

    top_words = final_counter.most_common(20)
    pd.DataFrame(top_words, columns=["word", "frequency"]).to_csv("parallel_output.csv", index=False)

if __name__ == "__main__":
    main()
