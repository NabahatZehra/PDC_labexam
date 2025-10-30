from mpi4py import MPI
import pandas as pd
import string
import time
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk, sys

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
STOP_WORDS = set(stopwords.words('english'))

def clean_and_tokenize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    words = word_tokenize(text)
    return [w for w in words if w.isalpha() and w not in STOP_WORDS]

def process_reviews(reviews):
    local_counter = Counter()
    for r in reviews:
        local_counter.update(clean_and_tokenize(r))
    return local_counter

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

file_path = "reviews.csv"
start_total = MPI.Wtime()

if rank == 0:
    df = pd.read_csv(file_path, nrows=20000)
    text_col = 'review_text' if 'review_text' in df.columns else 'Text'
    reviews = df[text_col].astype(str).tolist()

    # optional imbalance
    chunk_sizes = [len(reviews)//size + (500 if i == 0 else 0) for i in range(size)]
    chunks, start = [], 0
    for c in chunk_sizes:
        chunks.append(reviews[start:start+c])
        start += c

    for i in range(1, size):
        comm.send(chunks[i], dest=i, tag=11)

    t0 = MPI.Wtime()
    local_counter = process_reviews(chunks[0])
    t1 = MPI.Wtime()
    print(f"Rank {rank} processed {len(chunks[0])} lines in {t1 - t0:.2f}s")
    sys.stdout.flush()

    total_counter = local_counter.copy()
    for i in range(1, size):
        total_counter.update(comm.recv(source=i, tag=22))
else:
    data_chunk = comm.recv(source=0, tag=11)
    t0 = MPI.Wtime()
    local_counter = process_reviews(data_chunk)
    t1 = MPI.Wtime()
    print(f"Rank {rank} processed {len(data_chunk)} lines in {t1 - t0:.2f}s")
    sys.stdout.flush()
    comm.send(local_counter, dest=0, tag=22)

comm.Barrier()
end_total = MPI.Wtime()

if rank == 0:
    total_time = end_total - start_total
    print(f"\nTotal distributed time: {total_time:.2f}s")
    seq_time = 58.2
    print(f"Speedup over sequential: {seq_time / total_time:.2f}x")

    top_words = total_counter.most_common(20)
    pd.DataFrame(top_words, columns=["word", "frequency"]).to_csv("mpi_output.csv", index=False)
