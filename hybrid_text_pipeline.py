#!/usr/bin/env python3
"""
hybrid_text_pipeline.py

Hybrid MPI + multiprocessing pipeline for sentiment-specific word counts
Expected usage (example):
  mpiexec -n 2 python hybrid_text_pipeline.py /path/to/Reviews.csv --top 20

Dependencies:
  - mpi4py
  - pandas
  - python3 (multiprocessing builtin)
Install example:
  pip install mpi4py pandas

Notes:
  - Rank 0 processes positive reviews (score 4 or 5).
  - Rank 1 processes negative reviews (score 1 or 2).
  - Reviews with score == 3 are ignored (neutral).
"""

import sys
import time
import argparse
from collections import Counter, defaultdict
from multiprocessing import Pool, cpu_count
from functools import partial

# MPI import (mpi4py)
try:
    from mpi4py import MPI
except Exception as e:
    print("ERROR: mpi4py is required. Install with `pip install mpi4py` and run with mpiexec/mpirun.")
    raise

import pandas as pd
import re

# ---------- simple text cleaning/tokenization ----------
STOPWORDS = {
    'the','and','is','in','it','this','that','to','a','an','of','for','with','on','are','was','but','be','as',
    'by','they','i','we','you','he','she','not','or','if','so','from','at','have','has','had','my','me','do','does'
}

TOKEN_RE = re.compile(r"[a-zA-Z']{2,}")  # tokens of length >=2 (letters and apostrophes)

def clean_and_tokenize(text):
    if not isinstance(text, str):
        return []
    text = text.lower()
    # remove html tags, punctuation (keep apostrophes inside words)
    # simple approach
    tokens = TOKEN_RE.findall(text)
    tokens = [t.strip("'") for t in tokens if t.strip("'")]
    tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens

# ---------- per-review processing ----------
def process_review_chunk(chunk_rows, sentiment_mode):
    """
    chunk_rows: list of tuples (score, text)
    sentiment_mode: 'positive' or 'negative' or 'both'
    returns: Counter of words, processed_count
    """
    local_counter = Counter()
    processed = 0
    for score, text in chunk_rows:
        # filter by sentiment
        if sentiment_mode == 'positive':
            if score < 4:  # positive = 4 or 5
                continue
        elif sentiment_mode == 'negative':
            if score > 2:  # negative = 1 or 2
                continue
        else:
            # both: optionally skip neutrals (score==3)
            if score == 3:
                continue

        tokens = clean_and_tokenize(text)
        local_counter.update(tokens)
        processed += 1
    return local_counter, processed

def worker_map_rows(rows_and_mode):
    # helper for Pool.map - parameter is (rows_slice, sentiment_mode)
    rows_slice, sentiment_mode = rows_and_mode
    return process_review_chunk(rows_slice, sentiment_mode)

# ---------- MPI hybrid pipeline ----------
def hybrid_pipeline(csv_path, top_n=20, local_workers=None):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # timing
    global_start = MPI.Wtime()

    # Rank 0 loads CSV and prepares splits
    if rank == 0:
        print(f"[rank 0] loading dataset from: {csv_path}")
        df = pd.read_csv(csv_path)
        # Try common column names for score/text
        score_col = None
        text_col = None
        for candidate in ['Score','score','Ratings','Rating']:
            if candidate in df.columns:
                score_col = candidate
                break
        for candidate in ['Text','text','Review','review','Summary','summary']:
            if candidate in df.columns:
                # prefer 'Text' if present
                if candidate.lower() == 'text' or candidate == 'Text':
                    text_col = candidate
                    break
                if text_col is None:
                    text_col = candidate

        if score_col is None or text_col is None:
            raise ValueError("Couldn't find Score and Text columns in CSV. Columns found: " + ", ".join(df.columns))

        # create list of (score, text) tuples
        all_reviews = list(zip(df[score_col].astype(int).tolist(), df[text_col].astype(str).tolist()))
        total_reviews = len(all_reviews)
        # split into nearly equal chunks to scatter
        chunk_size = (total_reviews + size - 1) // size
        chunks = [all_reviews[i*chunk_size : (i+1)*chunk_size] for i in range(size)]
        # if last is empty, fill with empty list
        if len(chunks) < size:
            chunks += [[]] * (size - len(chunks))
    else:
        chunks = None
        total_reviews = None

    # measure scatter overhead separately
    scatter_start = MPI.Wtime()
    local_chunk = comm.scatter(chunks, root=0)  # each rank gets its chunk (list)
    scatter_end = MPI.Wtime()
    scatter_time = scatter_end - scatter_start

    # decide sentiment_mode for this rank
    # spec: rank 0 -> positive, rank 1 -> negative
    if rank == 0:
        sentiment_mode = 'positive'
    elif rank == 1:
        sentiment_mode = 'negative'
    else:
        sentiment_mode = 'positive' if (rank % 2 == 0) else 'negative'

    # local processing using multiprocessing Pool
    local_workers = local_workers or max(1, cpu_count() - 1)
    # break local_chunk into sub-slices for workers
    if len(local_chunk) == 0:
        slices = []
    else:
        slice_size = max(1, (len(local_chunk) + local_workers - 1) // local_workers)
        slices = [local_chunk[i*slice_size:(i+1)*slice_size] for i in range(local_workers)]

    proc_start = MPI.Wtime()
    local_counter = Counter()
    local_processed = 0
    if len(slices) > 0:
        # prepare args for map
        args = [(sl, sentiment_mode) for sl in slices]
        with Pool(processes=min(len(slices), local_workers)) as pool:
            results = pool.map(worker_map_rows, args)
        for c, p in results:
            local_counter.update(c)
            local_processed += p
    proc_end = MPI.Wtime()
    proc_time = proc_end - proc_start

    # prepare summary to send to root
    # we'll send top-K local counts and processed counts
    # but to be exact we can send the full dict as (word->count) (could be large)
    # For demo / practicality: send top (top_n*5) from each node to reduce communication
    k_send = max(top_n * 3, 100)
    local_top = local_counter.most_common(k_send)
    summary_payload = {
        'rank': rank,
        'sentiment_mode': sentiment_mode,
        'local_top': local_top,        # list of (word,count)
        'local_processed': local_processed,
        'proc_time': proc_time,
        'scatter_time': scatter_time
    }

    comm_bar_start = MPI.Wtime()
    all_summaries = comm.gather(summary_payload, root=0)
    comm_bar_end = MPI.Wtime()
    comm_overhead = comm_bar_end - comm_bar_start

    global_end = MPI.Wtime()
    hybrid_total_time = global_end - global_start

    # Root merges results
    if rank == 0:
        merged_counter_positive = Counter()
        merged_counter_negative = Counter()
        total_processed = 0
        per_node_info = []
        for s in all_summaries:
            per_node_info.append((s['rank'], s['sentiment_mode'], s['local_processed'], s['proc_time'], s['scatter_time']))
            total_processed += s['local_processed']
            if s['sentiment_mode'] == 'positive':
                merged_counter_positive.update(dict(s['local_top']))
            else:
                merged_counter_negative.update(dict(s['local_top']))

        # To get the true top words across all nodes we should sum all counters.
        # Because we only sent top-K from each node we may miss words; that's a tradeoff.
        # For more exactness, increase k_send or send full dicts.

        # Compose final merged Counter by re-aggregating partial tops
        # (this is approximate but good for demonstration)
        final_positive_top = merged_counter_positive.most_common(top_n)
        final_negative_top = merged_counter_negative.most_common(top_n)

        # compute "most common sentiment words" by combining positives and negatives
        combined = {}
        for w, c in final_positive_top:
            combined.setdefault(w, {'positive':0,'negative':0})
            combined[w]['positive'] = c
        for w, c in final_negative_top:
            combined.setdefault(w, {'positive':0,'negative':0})
            combined[w]['negative'] = c

        # print per-node info
        print("\n--- Per-node processing summary ---")
        for rn, sm, lp, pt, st in sorted(per_node_info):
            msg = f"Node {rn} ({sm}): processed {lp} reviews in {pt:.3f}s (scatter: {st:.3f}s)"
            print(msg)

        # estimate communication overhead as max of comm_bar durations? we measured total comm phase
        print(f"\nCommunication overhead (gather barrier): {comm_overhead:.3f}s")
        print(f"Hybrid total time: {hybrid_total_time:.3f}s")

        # estimate sequential baseline:
        # Run-time for a single-process sequential pass = sum(proc_time) (approx)
        sequential_est = sum(s['proc_time'] for s in all_summaries)
        # add scatter/gather overhead for sequential baseline? keep simple.
        hybrid_speedup = sequential_est / hybrid_total_time if hybrid_total_time > 0 else float('inf')
        print(f"Sequential estimated time (sum of node proc times): {sequential_est:.3f}s")
        print(f"Hybrid speedup (approx): {hybrid_speedup:.2f}x vs Sequential(est)")

        # print top words
        print("\n--- Top positive words (approx) ---")
        for w,c in final_positive_top:
            print(f"{w}: {c}")
        print("\n--- Top negative words (approx) ---")
        for w,c in final_negative_top:
            print(f"{w}: {c}")

        print("\n--- Most-common sentiment words (merged view) ---")
        combined_list = sorted(combined.items(), key=lambda x: (-(x[1].get('positive',0)+x[1].get('negative',0)), -x[1].get('positive',0)))
        for w,counts in combined_list[:top_n]:
            print(f"{w} -> positive: {counts.get('positive',0)}, negative: {counts.get('negative',0)}")

    # non-root can print a compact line too
    else:
        print(f"[rank {rank}] local processed: {local_processed} reviews, local proc_time: {proc_time:.3f}s, scatter_time: {scatter_time:.3f}s")

    # finalize (MPI will finalize on exit)
    return

# ---------- CLI ----------
def main():
    parser = argparse.ArgumentParser(description="Hybrid MPI + multiprocessing text pipeline")
    parser.add_argument('csv', help='path to reviews CSV (must contain Score and Text columns)')
    parser.add_argument('--top', type=int, default=20, help='top-N words to show')
    parser.add_argument('--workers', type=int, default=None, help='local worker processes per node (default = cpu_count()-1)')
    args = parser.parse_args()

    hybrid_pipeline(args.csv, top_n=args.top, local_workers=args.workers)

if __name__ == "__main__":
    main()
