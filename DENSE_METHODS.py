import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi

# ==============================
# 1. LOAD DATA FROM PARQUET (no timing indexing)
# ==============================
def load_corpus_parquet(parquet_path, text_column="text"):
    """Load all documents from a Parquet file into memory as a list of strings."""
    df = pd.read_parquet(parquet_path, columns=[text_column])
    corpus = df[text_column].astype(str).tolist()  # ensure all entries are strings
    return corpus

# Example usage:
corpus = load_corpus_parquet("city_articlesBigParquet.parquet")
print(f"Loaded {len(corpus)} documents.")

# ==============================
# 2. BM25 Indexing & Query Timing (same as before)
# ==============================
def benchmark_bm25(corpus, queries, warmup=True):
    tokenized_corpus = [doc.split(" ") for doc in corpus]

    start = time.time()
    bm25 = BM25Okapi(tokenized_corpus)
    indexing_time = time.time() - start

    if warmup:
        for q in queries:
            bm25.get_scores(q.split())

    query_times = []
    for q in queries:
        start = time.time()
        _ = bm25.get_scores(q.split())
        query_times.append(time.time() - start)

    avg_query_time = np.mean(query_times)

    return indexing_time, avg_query_time

# ==============================
# 3. TF-IDF Indexing & Query Timing (same as before)
# ==============================
def benchmark_tfidf(corpus, queries, warmup=True):
    vectorizer = TfidfVectorizer()

    start = time.time()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    indexing_time = time.time() - start

    if warmup:
        for q in queries:
            _ = vectorizer.transform([q])

    query_times = []
    for q in queries:
        start = time.time()
        _ = vectorizer.transform([q])
        query_times.append(time.time() - start)

    avg_query_time = np.mean(query_times)

    return indexing_time, avg_query_time

# ==============================
# 5. RUN BENCHMARKS
# ==============================
queries = [
    "capital of france",
    "largest city in Texas",
    "best programming language for AI",
    "history of the internet"
]

bm25_indexing, bm25_query = benchmark_bm25(corpus, queries)
tfidf_indexing, tfidf_query = benchmark_tfidf(corpus, queries)

# ==============================
# 6. PRINT RESULTS
# ==============================
print("\n=== Retrieval Benchmark Results ===")
print(f"BM25:  Indexing = {bm25_indexing:.4f} | Avg Query = {bm25_query:.6f}")
print(f"TF-IDF: Indexing = {tfidf_indexing:.4f} | Avg Query = {tfidf_query:.6f}")
